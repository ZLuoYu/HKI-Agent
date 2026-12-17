# services/aliyun_token.py

import os
import time
import threading

from dotenv import load_dotenv
from aliyunsdkcore.client import AcsClient
from aliyunsdkcore.request import CommonRequest


load_dotenv()


class AliyunTokenManager:
    """
    阿里云智能语音交互 Token 管理器。

    功能：
    1. 使用 AccessKey ID / Secret 获取 Token
    2. 自动缓存 Token
    3. Token 快过期时自动重新获取
    """

    def __init__(self):
        self.access_key_id = os.getenv("ALIYUN_ACCESS_KEY_ID")
        self.access_key_secret = os.getenv("ALIYUN_ACCESS_KEY_SECRET")
        self.region = os.getenv("ALIYUN_REGION", "cn-hangzhou")

        if not self.access_key_id:
            raise ValueError("缺少 ALIYUN_ACCESS_KEY_ID")

        if not self.access_key_secret:
            raise ValueError("缺少 ALIYUN_ACCESS_KEY_SECRET")

        self._token = None
        self._expire_time = 0
        self._lock = threading.Lock()

    def _request_new_token(self):
        """
        请求阿里云获取新的 Token。
        """

        client = AcsClient(
            self.access_key_id,
            self.access_key_secret,
            self.region
        )

        request = CommonRequest()

        request.set_method("POST")
        request.set_domain("nls-meta.cn-shanghai.aliyuncs.com")
        request.set_version("2019-02-28")
        request.set_action_name("CreateToken")

        response = client.do_action_with_exception(request)

        import json

        data = json.loads(response)

        token = data["Token"]["Id"]
        expire_time = int(data["Token"]["ExpireTime"])

        self._token = token
        self._expire_time = expire_time

        return token

    def get_token(self):
        """
        获取有效 Token。

        如果当前 Token 仍然有效，则直接返回缓存 Token。
        如果即将过期，则重新获取。
        """

        now = int(time.time())

        # 提前5分钟刷新
        if (
            self._token
            and self._expire_time > now + 300
        ):
            return self._token

        with self._lock:

            now = int(time.time())

            if (
                self._token
                and self._expire_time > now + 300
            ):
                return self._token

            return self._request_new_token()


# 全局 Token 管理器
_token_manager = None


def get_nls_token():
    global _token_manager

    if _token_manager is None:
        _token_manager = AliyunTokenManager()

    return _token_manager.get_token()