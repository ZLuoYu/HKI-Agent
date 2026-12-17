# services/aliyun_tts.py

import os
import requests

from dotenv import load_dotenv

from services.aliyun_token import get_nls_token


load_dotenv()


class AliyunTTS:

    def __init__(self):

        self.app_key = os.getenv(
            "ALIYUN_APP_KEY"
        )

        if not self.app_key:

            raise ValueError(
                "缺少 ALIYUN_APP_KEY"
            )

        # =====================================================
        # 阿里云 TTS
        # =====================================================

        self.url = (
            "https://nls-gateway.aliyuncs.com/"
            "stream/v1/tts"
        )

        # =====================================================
        # 音色
        #
        # 默认继续使用 xiaoyun
        #
        # 以后可以直接在 .env 中：
        #
        # ALIYUN_TTS_VOICE=xxxx
        #
        # 不需要修改代码
        # =====================================================

        self.voice = os.getenv(
            "ALIYUN_TTS_VOICE",
            "xiaoyun"
        )

        # =====================================================
        # 参数
        # =====================================================

        self.sample_rate = int(
            os.getenv(
                "ALIYUN_TTS_SAMPLE_RATE",
                "16000"
            )
        )

        self.format = os.getenv(
            "ALIYUN_TTS_FORMAT",
            "wav"
        )

        self.volume = int(
            os.getenv(
                "ALIYUN_TTS_VOLUME",
                "50"
            )
        )

        self.speech_rate = int(
            os.getenv(
                "ALIYUN_TTS_SPEECH_RATE",
                "0"
            )
        )

        self.pitch_rate = int(
            os.getenv(
                "ALIYUN_TTS_PITCH_RATE",
                "0"
            )
        )

        # HTTP连接参数
        self.timeout = int(
            os.getenv(
                "ALIYUN_TTS_TIMEOUT",
                "30"
            )
        )

    # =========================================================
    # 合成音频
    # =========================================================

    def synthesize_bytes(
        self,
        text
    ):

        if not text or not text.strip():

            raise ValueError(
                "TTS文本不能为空"
            )

        text = text.strip()

        token = get_nls_token()

        params = {

            "appkey":
                self.app_key,

            "token":
                token,

            "text":
                text,

            "format":
                self.format,

            "sample_rate":
                self.sample_rate,

            "voice":
                self.voice,

            "volume":
                self.volume,

            "speech_rate":
                self.speech_rate,

            "pitch_rate":
                self.pitch_rate
        }

        print()
        print(
            "[TTS] 开始合成：",
            text
        )

        print(
            "[TTS] voice:",
            self.voice
        )

        try:

            response = requests.get(

                self.url,

                params=params,

                timeout=self.timeout
            )

        except requests.Timeout:

            raise RuntimeError(
                "阿里云TTS请求超时"
            )

        except Exception as e:

            raise RuntimeError(
                f"请求阿里云TTS失败：{e}"
            )

        content_type = (

            response.headers.get(
                "Content-Type"
            )

            or ""

        ).lower()

        print(
            "[TTS] HTTP:",
            response.status_code
        )

        print(
            "[TTS] Content-Type:",
            content_type
        )

        print(
            "[TTS] 音频长度:",
            len(response.content)
        )

        # =====================================================
        # HTTP错误
        # =====================================================

        if response.status_code != 200:

            try:

                error_data = response.json()

            except Exception:

                error_data = response.text

            raise RuntimeError(
                "阿里云TTS失败："
                f"{error_data}"
            )

        # =====================================================
        # JSON错误
        # =====================================================

        if "json" in content_type:

            try:

                data = response.json()

            except Exception:

                data = response.text

            raise RuntimeError(
                "阿里云TTS返回错误："
                f"{data}"
            )

        # =====================================================
        # 空音频
        # =====================================================

        if not response.content:

            raise RuntimeError(
                "阿里云TTS返回空音频"
            )

        # =====================================================
        # 返回
        # =====================================================

        return {

            "audio":
                response.content,

            "content_type":
                content_type
                or "audio/mpeg"
        }

    # =========================================================
    # 保存文件
    # =========================================================

    def synthesize(
        self,
        text,
        output_path
    ):

        result = self.synthesize_bytes(
            text
        )

        with open(
            output_path,
            "wb"
        ) as f:

            f.write(
                result["audio"]
            )

        print(
            "[TTS] 音频保存成功：",
            output_path
        )

        return output_path