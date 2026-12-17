# services/aliyun_asr.py

import os
import json
import threading
import time

import nls
from dotenv import load_dotenv

from services.aliyun_token import get_nls_token


load_dotenv()


class AliyunRealtimeASR:
    """
    阿里云实时语音识别

    设计原则：
    ------------------------------------------------
    一个 AliyunRealtimeASR 实例 = 一个阿里云 ASR Task

    一轮面试回答：
        start()
            ↓
        send_audio()
            ↓
        SentenceBegin / ResultChanged / SentenceEnd
            ↓
        stop()
            ↓
        本实例彻底结束

    下一轮回答：
        创建新的 AliyunRealtimeASR 实例
        ↓
        start()
        ↓
        ...

    不建议一个 ASR Task 跨越整个 10 轮面试。

    浏览器：
        PCM 16kHz / 16bit / 单声道

    后端：
        持续 send_audio()

    阿里云：
        SentenceBegin
            -> 用户开始说话

        ResultChanged
            -> 实时中间结果

        SentenceEnd
            -> 当前语音片段最终结果

        TranscriptionCompleted
            -> 当前 ASR Task 完成
    """

    def __init__(
        self,
        on_sentence_begin=None,
        on_sentence_end=None,
        on_result_changed=None,
        on_error=None,
        on_close=None
    ):

        # =========================================================
        # 基础配置
        # =========================================================

        self.app_key = os.getenv("ALIYUN_APP_KEY")

        if not self.app_key:
            raise ValueError("缺少 ALIYUN_APP_KEY")

        self.url = "wss://nls-gateway.aliyuncs.com/ws/v1"

        # =========================================================
        # 回调
        # =========================================================

        self.on_sentence_begin_callback = on_sentence_begin
        self.on_sentence_end_callback = on_sentence_end
        self.on_result_changed_callback = on_result_changed
        self.on_error_callback = on_error
        self.on_close_callback = on_close

        # =========================================================
        # SDK对象
        # =========================================================

        self.recognizer = None

        # =========================================================
        # 生命周期状态
        # =========================================================

        # start() 成功以后 True
        self.started = False

        # 阿里云 websocket 已关闭以后 True
        self.closed = True

        # 是否发生过 ASR 错误
        self.error_occurred = False

        # 当前 Task 是否已经正常完成
        self.completed = False

        # =========================================================
        # 当前识别状态
        # =========================================================

        self.latest_text = ""

        self._last_final_text = ""

        self.sentence_active = False

        self.last_sentence_begin_time = 0.0

        self.last_result_time = 0.0

        self.last_sentence_end_time = 0.0

        # =========================================================
        # Task信息
        # =========================================================

        self.task_started_at = 0.0

        self.task_id = None

        # =========================================================
        # 线程锁
        # =========================================================

        self._lock = threading.Lock()

    # =========================================================
    # 启动
    # =========================================================

    def start(self):

        # ---------------------------------------------------------
        # 防止同一个实例重复 start()
        # ---------------------------------------------------------

        with self._lock:

            if self.started and not self.closed:

                print(
                    "[ASR] 当前ASR Task仍在运行，忽略重复start()"
                )

                return

        # ---------------------------------------------------------
        # 每一次 start 都重新获取 Token
        # ---------------------------------------------------------

        token = get_nls_token()

        # ---------------------------------------------------------
        # 重置生命周期状态
        # ---------------------------------------------------------

        with self._lock:

            self.started = False

            self.closed = False

            self.error_occurred = False

            self.completed = False

            self.latest_text = ""

            self._last_final_text = ""

            self.sentence_active = False

            self.last_sentence_begin_time = 0.0

            self.last_result_time = 0.0

            self.last_sentence_end_time = 0.0

            self.task_started_at = time.monotonic()

            self.task_id = None

        # =========================================================
        # on_start
        # =========================================================

        def on_start(message, *args):

            print(
                "[ASR] WebSocket 已连接"
            )

            if message:

                print(
                    "[ASR] start:",
                    message
                )

                # -------------------------------------------------
                # 尝试从阿里云返回结果中获取 task_id
                # -------------------------------------------------

                try:

                    data = json.loads(message)

                    task_id = (
                        data
                        .get("header", {})
                        .get("task_id")
                    )

                    if task_id:

                        with self._lock:

                            self.task_id = task_id

                        print(
                            "[ASR] Task ID:",
                            task_id
                        )

                except Exception:
                    pass

        # =========================================================
        # SentenceBegin
        # =========================================================

        def on_sentence_begin(message, *args):

            now = time.monotonic()

            with self._lock:

                self.sentence_active = True

                self.last_sentence_begin_time = now

                self.last_result_time = now

                # -------------------------------------------------
                # 新一句开始
                # 不沿用上一句 latest_text
                # -------------------------------------------------

                self.latest_text = ""

            print(
                "[ASR] SentenceBegin:",
                message
            )

            if self.on_sentence_begin_callback:

                try:

                    self.on_sentence_begin_callback(
                        message
                    )

                except Exception as e:

                    print(
                        "[ASR] SentenceBegin回调失败：",
                        e
                    )

        # =========================================================
        # ResultChanged
        # =========================================================

        def on_result_changed(message, *args):

            try:

                data = json.loads(message)

                payload = data.get(
                    "payload",
                    {}
                )

                text = (
                    payload.get(
                        "result",
                        ""
                    )
                    or ""
                ).strip()

                if not text:

                    return

                now = time.monotonic()

                with self._lock:

                    self.latest_text = text

                    self.last_result_time = now

                    self.sentence_active = True

                print(
                    "[ASR] 实时识别：",
                    text
                )

                if self.on_result_changed_callback:

                    try:

                        self.on_result_changed_callback(
                            text
                        )

                    except Exception as e:

                        print(
                            "[ASR] 实时结果回调失败：",
                            e
                        )

            except Exception as e:

                print(
                    "[ASR] ResultChanged解析失败：",
                    e
                )

        # =========================================================
        # SentenceEnd
        # =========================================================

        def on_sentence_end(message, *args):

            print(
                "[ASR] SentenceEnd:",
                message
            )

            try:

                data = json.loads(message)

                payload = data.get(
                    "payload",
                    {}
                )

                text = (
                    payload.get(
                        "result",
                        ""
                    )
                    or ""
                ).strip()

                # -------------------------------------------------
                # SentenceEnd 没有 result
                # 使用最后一次中间结果
                # -------------------------------------------------

                if not text:

                    with self._lock:

                        text = self.latest_text

                text = text.strip()

                if not text:

                    return

                now = time.monotonic()

                with self._lock:

                    self.last_sentence_end_time = now

                    # -------------------------------------------------
                    # 注意：
                    #
                    # SentenceEnd ≠ 整个回答结束
                    #
                    # 这里只代表阿里云认为这一小段结束。
                    #
                    # 用户之后仍然可以继续说。
                    # -------------------------------------------------

                    self.sentence_active = False

                # =================================================
                # 防止同一个最终结果重复提交
                # =================================================

                normalized = "".join(
                    text.split()
                )

                with self._lock:

                    if (
                        normalized
                        and normalized
                        == self._last_final_text
                    ):

                        return

                    self._last_final_text = normalized

                print(
                    "[ASR] 最终识别：",
                    text
                )

                if self.on_sentence_end_callback:

                    try:

                        self.on_sentence_end_callback(
                            text
                        )

                    except Exception as e:

                        print(
                            "[ASR] 最终结果回调失败：",
                            e
                        )

            except Exception as e:

                print(
                    "[ASR] SentenceEnd解析失败：",
                    e
                )

        # =========================================================
        # TranscriptionCompleted
        # =========================================================

        def on_completed(message, *args):

            print(
                "[ASR] TranscriptionCompleted:",
                message
            )

            with self._lock:

                self.completed = True

            # -----------------------------------------------------
            # 注意：
            #
            # Completed 表示当前 ASR Task 完成。
            # 它不应该让 app.py 误以为整个面试结束。
            #
            # 当前轮结束后，由 app.py 决定是否创建新的 ASR。
            # -----------------------------------------------------

        # =========================================================
        # Error
        # =========================================================

        def on_error(message, *args):

            print(
                "[ASR] ERROR:",
                message
            )

            with self._lock:

                self.error_occurred = True

                self.started = False

                self.closed = True

            if self.on_error_callback:

                try:

                    self.on_error_callback(
                        message
                    )

                except Exception as e:

                    print(
                        "[ASR] ERROR回调失败：",
                        e
                    )

        # =========================================================
        # Close
        # =========================================================

        def on_close(*args):

            print(
                "[ASR] WebSocket 已关闭"
            )

            with self._lock:

                self.closed = True

                self.started = False

            if self.on_close_callback:

                try:

                    self.on_close_callback()

                except Exception as e:

                    print(
                        "[ASR] Close回调失败：",
                        e
                    )

        # =========================================================
        # 创建新的识别器
        # =========================================================

        try:

            self.recognizer = nls.NlsSpeechTranscriber(

                url=self.url,

                token=token,

                appkey=self.app_key,

                on_start=on_start,

                on_sentence_begin=on_sentence_begin,

                on_sentence_end=on_sentence_end,

                on_result_changed=on_result_changed,

                on_completed=on_completed,

                on_error=on_error,

                on_close=on_close
            )

        except Exception as e:

            with self._lock:

                self.started = False

                self.closed = True

                self.error_occurred = True

            print(
                "[ASR] 创建识别器失败：",
                e
            )

            raise

        # =========================================================
        # 日志
        # =========================================================

        print("=" * 60)

        print(
            "[ASR] 启动新的实时语音识别 Task"
        )

        print(
            "[ASR] URL:",
            self.url
        )

        print(
            "[ASR] AppKey:",
            self.app_key
        )

        print(
            "[ASR] 本Task开始时间:",
            time.strftime(
                "%H:%M:%S"
            )
        )

        print("=" * 60)

        # =========================================================
        # 启动
        # =========================================================

        try:

            result = self.recognizer.start(

                aformat="pcm",

                sample_rate=16000,

                ch=1,

                enable_intermediate_result=True,

                enable_punctuation_prediction=True,

                enable_inverse_text_normalization=True
            )

            if result is not None:

                print(
                    "[ASR] start返回：",
                    result
                )

        except Exception as e:

            print(
                "[ASR] 启动失败：",
                e
            )

            with self._lock:

                self.started = False

                self.closed = True

                self.error_occurred = True

            # -----------------------------------------------------
            # 启动失败后释放 recognizer
            # -----------------------------------------------------

            self.recognizer = None

            raise

        # =========================================================
        # 启动成功
        # =========================================================

        with self._lock:

            self.started = True

            self.closed = False

            self.error_occurred = False

            self.completed = False

            self.task_started_at = time.monotonic()

        print(
            "[ASR] 实时识别启动成功"
        )

        print(
            "[ASR] 当前Task可以接收浏览器PCM音频"
        )

    # =========================================================
    # 发送音频
    # =========================================================

    def send_audio(
        self,
        audio_data: bytes
    ):

        # ---------------------------------------------------------
        # 快速状态判断
        # ---------------------------------------------------------

        with self._lock:

            started = self.started

            closed = self.closed

            recognizer = self.recognizer

        if not started:

            return

        if closed:

            return

        if recognizer is None:

            return

        if not audio_data:

            return

        try:

            recognizer.send_audio(
                audio_data
            )

        except Exception as e:

            print(
                "[ASR] send_audio失败：",
                e
            )

            # -----------------------------------------------------
            # 发送失败通常意味着当前 Task 已经不可继续使用
            # -----------------------------------------------------

            with self._lock:

                self.started = False

                self.closed = True

                self.error_occurred = True

    # =========================================================
    # 停止
    # =========================================================

    def stop(self):

        # ---------------------------------------------------------
        # 先把状态设置为不可发送
        # 防止 stop() 和 send_audio() 并发
        # ---------------------------------------------------------

        with self._lock:

            recognizer = self.recognizer

            self.started = False

        if not recognizer:

            with self._lock:

                self.closed = True

            return

        print(
            "[ASR] 正在停止当前实时识别 Task..."
        )

        try:

            recognizer.stop()

        except Exception as e:

            print(
                "[ASR] stop失败：",
                e
            )

        # ---------------------------------------------------------
        # 当前 Task 生命周期结束
        # ---------------------------------------------------------

        with self._lock:

            self.closed = True

        print(
            "[ASR] 实时识别已停止"
        )

        # ---------------------------------------------------------
        # 不在这里立即把 recognizer = None
        #
        # 某些 SDK 版本的 stop() 可能还会触发
        # on_completed / on_close 回调。
        #
        # 等当前对象彻底不用以后，
        # 下一轮直接创建新的 AliyunRealtimeASR 实例。
        # ---------------------------------------------------------

    # =========================================================
    # 强制释放
    # =========================================================

    def close(self):

        """
        强制结束当前 ASR Task。

        app.py 在：
            面试结束
            WebSocket断开
            用户退出
            ASR异常
        等情况下可以调用。

        close() 和 stop() 的区别：

            stop()
                正常停止当前识别

            close()
                强制把当前对象标记为不可继续使用
        """

        print(
            "[ASR] 正在关闭当前ASR实例..."
        )

        with self._lock:

            recognizer = self.recognizer

            self.started = False

            self.closed = True

        if recognizer:

            try:

                recognizer.stop()

            except Exception as e:

                print(
                    "[ASR] close时stop失败：",
                    e
                )

        print(
            "[ASR] 当前ASR实例已关闭"
        )

    # =========================================================
    # 状态
    # =========================================================

    def is_speaking(self):

        """
        当前是否处于某个语音片段中。
        """

        with self._lock:

            return self.sentence_active

    # =========================================================

    def get_latest_text(self):

        """
        获取当前最新识别结果。
        """

        with self._lock:

            return self.latest_text

    # =========================================================

    def is_alive(self):

        """
        当前 ASR Task 是否还可以接收音频。

        注意：
            这是判断“ASR连接是否还能工作”，
            不是判断用户有没有讲话。
        """

        with self._lock:

            return (
                self.started
                and not self.closed
                and self.recognizer is not None
            )

    # =========================================================

    def is_closed(self):

        """
        当前 ASR Task 是否已经关闭。
        """

        with self._lock:

            return self.closed

    # =========================================================

    def has_error(self):

        """
        当前 ASR Task 是否发生过错误。
        """

        with self._lock:

            return self.error_occurred

    # =========================================================

    def is_completed(self):

        """
        当前 ASR Task 是否收到 TranscriptionCompleted。
        """

        with self._lock:

            return self.completed

    # =========================================================

    def get_task_id(self):

        """
        获取当前阿里云 ASR Task ID。
        """

        with self._lock:

            return self.task_id

    # =========================================================

    def get_task_age(self):

        """
        获取当前 ASR Task 已运行多少秒。

        后续 app.py 可以利用这个值做保护，
        例如：

            if asr.get_task_age() > 20:
                ...

        但具体是否需要主动轮换 Task，
        由 app.py 的面试生命周期决定。
        """

        with self._lock:

            if not self.task_started_at:

                return 0.0

            return (
                time.monotonic()
                - self.task_started_at
            )