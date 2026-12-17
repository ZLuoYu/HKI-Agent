import os
import time
import cv2

from ultralytics import YOLO


class ClothingDetector:
    """
    服装类型检测器

    使用 YOLOv8 检测：
    sunglasses
    hats
    jackets
    shirts
    pants
    shorts
    skirts
    dresses
    bags
    shoes

    为降低 CPU 占用，不会每一帧都执行模型。
    """

    CLASS_MAP = {
        "sunglasses": "太阳镜",
        "hats": "帽子",
        "hat": "帽子",

        "jackets": "外套",
        "jacket": "外套",

        "shirts": "衬衫",
        "shirt": "衬衫",

        "pants": "长裤",
        "pant": "长裤",

        "shorts": "短裤",
        "short": "短裤",

        "skirts": "裙子",
        "skirt": "裙子",

        "dresses": "连衣裙",
        "dress": "连衣裙",

        "bags": "包",
        "bag": "包",

        "shoes": "鞋",
        "shoe": "鞋",
    }

    MAIN_CLOTHING = {
        "衬衫",
        "长裤",
        "短裤",
        "裙子",
        "连衣裙",
        "外套",
    }

    def __init__(
        self,
        model_path=None,
        conf=0.35,
        imgsz=320,
        interval=1.5,
    ):
        if model_path is None:
            model_path = os.path.join(
                os.path.dirname(__file__),
                "models",
                "fashion_best.pt"
            )

        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"服装模型不存在：{model_path}"
            )

        self.model_path = model_path
        self.conf = conf
        self.imgsz = imgsz

        # 两次服装检测之间至少间隔多少秒
        self.interval = interval

        self.model = YOLO(model_path)

        self.last_time = 0.0

        self.last_result = {
            "clothing_detected": False,
            "clothing_count": 0,
            "clothing_types": [],
            "clothing_items": [],
        }

    def _detect(self, frame):
        results = self.model.predict(
            source=frame,
            conf=self.conf,
            imgsz=self.imgsz,
            device="cpu",
            verbose=False,
        )

        if not results:
            return {
                "clothing_detected": False,
                "clothing_count": 0,
                "clothing_types": [],
                "clothing_items": [],
            }

        result = results[0]

        if result.boxes is None:
            return {
                "clothing_detected": False,
                "clothing_count": 0,
                "clothing_types": [],
                "clothing_items": [],
            }

        names = result.names

        items = []

        for box in result.boxes:
            cls_id = int(box.cls[0])
            confidence = float(box.conf[0])

            raw_name = names.get(cls_id, str(cls_id))

            raw_name = raw_name.lower().strip()

            chinese_name = self.CLASS_MAP.get(
                raw_name,
                raw_name
            )

            xyxy = box.xyxy[0].tolist()

            items.append({
                "type": chinese_name,
                "raw_type": raw_name,
                "confidence": round(confidence, 3),
                "bbox": [
                    round(float(x), 1)
                    for x in xyxy
                ]
            })

        types = []

        for item in items:
            if item["type"] not in types:
                types.append(item["type"])

        return {
            "clothing_detected": len(items) > 0,
            "clothing_count": len(items),
            "clothing_types": types,
            "clothing_items": items,
        }

    def process(self, frame):
        """
        frame:
            OpenCV BGR image
        """

        now = time.monotonic()

        # 没到检测时间，直接使用上一次结果
        if now - self.last_time < self.interval:
            return {
                **self.last_result,
                "clothing_cached": True,
            }

        self.last_time = now

        try:
            result = self._detect(frame)

            self.last_result = result

            return {
                **result,
                "clothing_cached": False,
            }

        except Exception as e:
            return {
                **self.last_result,
                "clothing_cached": True,
                "clothing_error": str(e),
            }

    def close(self):
        self.model = None