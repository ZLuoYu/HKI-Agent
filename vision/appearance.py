class AppearanceAnalyzer:

    def analyze(self, vision_result):
        clothing_types = vision_result.get(
            "clothing_types",
            []
        )

        clothing_items = vision_result.get(
            "clothing_items",
            []
        )

        person_count = vision_result.get(
            "yolo",
            {}
        ).get(
            "person_count",
            0
        )

        # 没检测到人
        if person_count == 0:
            return {
                "appearance_state": "no_person",
                "appearance_label": "未检测到面试者",
                "appearance_level": "unknown",
                "appearance_clothing_types": [],
            }

        # 多人
        if person_count > 1:
            return {
                "appearance_state": "multiple_persons",
                "appearance_label": "检测到多人",
                "appearance_level": "unknown",
                "appearance_clothing_types": clothing_types,
            }

        # 暂时没有识别到具体衣物
        if not clothing_types:
            return {
                "appearance_state": "unknown",
                "appearance_label": "暂未识别到明确衣物类型",
                "appearance_level": "unknown",
                "appearance_clothing_types": [],
            }

        # 找主要衣物
        main_clothing = []

        for item_type in clothing_types:
            if item_type in {
                "衬衫",
                "长裤",
                "短裤",
                "裙子",
                "连衣裙",
                "外套",
            }:
                main_clothing.append(item_type)

        if main_clothing:
            label = (
                "、".join(main_clothing)
                + "等"
            )

            return {
                "appearance_state": "clothing_detected",
                "appearance_label": f"识别到：{label}",
                "appearance_level": "normal",
                "appearance_clothing_types": clothing_types,
            }

        return {
            "appearance_state": "accessories_detected",
            "appearance_label": (
                "识别到服饰配件："
                + "、".join(clothing_types)
            ),
            "appearance_level": "unknown",
            "appearance_clothing_types": clothing_types,
        }

    def close(self):
        pass