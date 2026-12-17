from agent import HousekeepingAgent


#命令行测试文件

def print_requirements(requirements):
    print("\n" + "=" * 60)
    print("【雇主招聘要求】")
    print("=" * 60)

    for i, item in enumerate(requirements, 1):

        hard_text = "硬性要求" if item["hard"] else "普通要求"

        print(
            f"{i}. {item['requirement']}"
            f"  [{item['type']}]"
            f"  [{hard_text}]"
        )


def print_requirement_status(requirements):
    print("\n" + "-" * 60)
    print("【招聘要求验证结果】")
    print("-" * 60)

    status_map = {
        "met": "✓ 满足",
        "unmet": "✗ 不满足",
        "unverified": "? 未验证"
    }

    for item in requirements:

        status = status_map.get(
            item["status"],
            item["status"]
        )

        print(
            f"{status}  {item['requirement']}"
        )

        if item.get("evidence"):
            print(
                f"     证据：{item['evidence']}"
            )


def main():

    print("=" * 60)
    print("智慧家政 AI 面试官 V0.7")
    print("规则驱动面试引擎")
    print("=" * 60)

    employer_requirement = input(
        "\n请输入雇主招聘要求：\n"
    ).strip()

    resume = input(
        "\n请输入候选人简历：\n"
    ).strip()

    if not employer_requirement:
        print("❌ 雇主招聘要求不能为空。")
        return

    if not resume:
        print("❌ 候选人简历不能为空。")
        return

    agent = HousekeepingAgent()

    try:

        # =====================================================
        # 第一阶段：识别岗位
        # =====================================================

        print("\n正在识别岗位……")

        job_name = agent.identify_job(
            employer_requirement
        )

        print(
            f"✓ 识别岗位：{job_name}"
        )

        # =====================================================
        # 第二阶段：提取招聘要求
        # =====================================================

        print("\n正在解析雇主招聘要求……")

        requirements = agent.extract_employer_requirements(
            employer_requirement
        )

        print_requirements(requirements)

        # =====================================================
        # 第三阶段：分析简历
        # =====================================================

        print("\n正在分析候选人简历……")

        candidate_analysis = agent.analyze_candidate(
            employer_requirement,
            resume
        )

        print(
            "\n【简历初步分析】"
        )

        print(
            candidate_analysis.get(
                "summary",
                ""
            )
        )

        print_requirement_status(
            agent.requirement_status
        )

        # =====================================================
        # 第四阶段：开始面试
        # =====================================================

        print("\n" + "=" * 60)
        print("【AI 面试开始】")
        print("=" * 60)

        question = agent.generate_first_question()

        max_rounds = 12

        for round_number in range(
            1,
            max_rounds + 1
        ):

            print(
                f"\n\n第 {round_number} 轮"
            )

            print(
                "\nAI 面试官："
            )

            print(question)

            answer = input(
                "\n候选人：\n"
            ).strip()

            if not answer:
                print(
                    "候选人没有输入回答，本轮结束。"
                )
                break

            # 保存面试记录
            agent.interview_history.append(
                {
                    "round": round_number,
                    "question": question,
                    "answer": answer
                }
            )

            # -------------------------------------------------
            # 如果当前是招聘要求验证
            # -------------------------------------------------

            if agent.current_requirement_index is not None:

                analysis = agent.analyze_answer(
                    question,
                    answer
                )

                print(
                    "\n【回答分析】"
                )

                print(
                    f"状态：{analysis.get('status')}"
                )

                print(
                    f"证据：{analysis.get('evidence', '')}"
                )

                next_step = agent.generate_next_question(
                    analysis
                )

                action = next_step.get(
                    "action"
                )

                # 已经进入专业能力阶段
                if action == "professional":

                    print(
                        "\n✓ 雇主招聘要求已经完成验证。"
                    )

                    question = (
                        agent.generate_professional_question()
                    )

                    if not question:
                        break

                    continue

                # 所有招聘要求已经处理完
                if action == "end":

                    break

                question = next_step.get(
                    "question",
                    ""
                )

                if not question:
                    break

                continue

            # -------------------------------------------------
            # 专业能力面试
            # -------------------------------------------------

            professional_analysis = (
                agent.analyze_professional_answer(
                    question,
                    answer
                )
            )

            print(
                "\n【专业能力评价】"
            )

            print(
                f"评分："
                f"{professional_analysis.get('score', 0)}"
            )

            print(
                f"评价："
                f"{professional_analysis.get('comment', '')}"
            )

            # 获取下一项专业能力
            question = (
                agent.generate_professional_question()
            )

            if not question:
                print(
                    "\n✓ 专业能力面试完成。"
                )
                break

        # =====================================================
        # 第五阶段：最终评价
        # =====================================================

        print("\n" + "=" * 60)
        print("【最终面试评价】")
        print("=" * 60)

        final_result = (
            agent.generate_final_evaluation()
        )

        print_requirement_status(
            final_result[
                "recruitment_requirements"
            ]
        )

        print("\n【评分】")

        print(
            f"招聘要求匹配度："
            f"{final_result['recruitment_match_score']}/100"
        )

        print(
            f"专业能力评分："
            f"{final_result['professional_score']}/100"
        )

        print(
            f"\n最终推荐："
            f"{final_result['recommendation']}"
        )

        print(
            "\n【综合评价】"
        )

        print(
            final_result["summary"]
        )

        print(
            "\n【候选人优势】"
        )

        for item in final_result["strengths"]:
            print(
                f"- {item}"
            )

        print(
            "\n【需要关注】"
        )

        for item in final_result["risks"]:
            print(
                f"- {item}"
            )

        print(
            "\n【面试结论】"
        )

        print(
            final_result["interview_conclusion"]
        )

        print("\n" + "=" * 60)
        print("面试结束")
        print("=" * 60)

    except Exception as e:

        print(
            "\n❌ 程序运行出错："
        )

        print(e)

    finally:

        agent.close()


if __name__ == "__main__":
    main()