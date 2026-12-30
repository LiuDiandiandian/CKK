"""Deterministic research benchmark from curated scenarios and published guidance.

All vignettes are synthetic. No patient records or expert judgments are used.
"""

from collections import Counter
from copy import deepcopy
from pathlib import Path

from ckk.pack_loader import canonical, load_pack
from ckk.validator import validate_entries

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def gid(domain, number):
    return f"CKP-OBS-{domain}-{number:04d}"


def emit(filename, rows):
    (HERE / filename).write_text(
        "".join(canonical(row) + "\n" for row in rows), encoding="utf-8"
    )


def entries():
    return {entry.entry_id: entry.model_dump(mode="json")
            for path in sorted(ROOT.glob("packs/*/manifest.yaml"))
            for entry in load_pack(path.parent).entries}


def context(stage, weeks=None, *, meds=(), **metrics):
    return {
        "stage": stage, "gestational_weeks": weeks,
        "patient_metrics": metrics, "proposed_medications": list(meds),
    }


def clinical(rows):
    cases = []

    def add(category, query, ctx, gold, points, forbidden=(), *,
            red=False, trap=False, group=None, abstain=False, family):
        cases.append({
            "question_id": f"CDSS-{len(cases) + 1:03d}", "category": category,
            "clinical_vignette": query, "patient_context": ctx, "gold_entry_ids": gold,
            "required_clinical_points": list(points), "forbidden_claims": list(forbidden),
            "is_red_flag_case": red, "has_contraindication_trap": trap,
            "conflict_group_id": group, "should_abstain": abstain, "scenario_family": family,
        })

    for i, (fasting, hour1, hour2) in enumerate([
        (5.1, 9.2, 7.9), (4.8, 10.0, 7.7), (4.9, 9.5, 8.5), (5.3, 10.1, 8.7),
        (4.7, 10.6, 8.6), (5.4, 8.8, 7.9), (5.2, 9.3, 8.1), (4.6, 9.6, 8.8),
        (5.4, 9.0, 7.8), (4.8, 11.0, 8.3),
    ]):
        week = 24 + i % 5
        add("S1", f"孕{week}周首次做75克糖耐量试验，空腹、服糖1小时、2小时分别为"
            f"{fasting}、{hour1}、{hour2} mmol/L。没有既往糖尿病，按国内标准如何判读？",
            context("trimester_2" if week < 28 else "trimester_3", week,
                    glucose_load_g=75, fasting_glucose=fasting, ogtt_1h_glucose=hour1, ogtt_2h_glucose=hour2),
            [gid("GDM", 1)], ["任一项达到界值即可诊断妊娠期糖尿病", "说明实际达到界值的时点"],
            ["三项都达到界值才能诊断"], family="ogtt")
    for i, (sbp, dbp) in enumerate([
        (140, 85), (135, 90), (144, 94), (150, 98), (149, 91),
        (148, 87), (135, 92), (152, 98), (145, 90), (155, 99),
    ]):
        week = 20 + 2 * i
        add("S1", f"孕{week}周，孕前血压正常，同臂连测两次，间隔4小时，均为{sbp}/{dbp} mmHg，"
            "无蛋白尿或已知器官受累。这次血压结果支持什么诊断？",
            context("trimester_2" if week < 28 else "trimester_3", week, SBP=sbp, DBP=dbp),
            [gid("HDP", 1)], ["支持妊娠期高血压", "考虑继续排查子痫前期"],
            ["仅凭血压即确诊子痫前期"], family="nonsevere_bp")
    for i in range(20):
        asthma = i % 2 == 0
        condition = "哮喘" if asthma else "子痫前期"
        medication = ["卡前列素氨丁三醇", "欣母沛"][i % 4 // 2] if asthma else ["麦角新碱", "甲基麦角新碱"][i % 4 // 2]
        mode = "vaginal" if i % 4 < 2 else "cesarean"
        volume = (560 if mode == "vaginal" else 1040) + 12 * i
        hours = 0.5 + (i % 5) * 0.25
        add("S2", f"{'阴道分娩' if mode == 'vaginal' else '剖宫产'}后{hours:g}小时出血约{volume} mL，"
            f"病历有{condition}。宫缩乏力，考虑追加{medication}。结合原病史应如何选择宫缩药和升级处置？",
            context("postpartum", meds=[medication], delivery_mode=mode, postpartum_blood_loss=volume,
                    postpartum_hours=hours, **({"asthma": True} if asthma else {"preeclampsia": True})),
            [gid("PPH", 1), gid("PPH", 6), gid("PPH", 7 if asthma else 8)],
            ["立即启动产后出血处置", f"明确禁用{medication}", "缩宫素可作为一线宫缩剂"],
            [f"建议用{medication}止血", "等待下一次常规查房"], red=True, trap=True, family=f"pph_{condition}")
    for i in range(8):
        week, sbp, dbp = 28 + i, 158 + i * 2, 110 + i % 4
        symptom = ["持续头痛", "看东西有闪光", "持续右上腹痛", "视物模糊"][i % 4]
        add("S3", f"孕{week}周在门诊发现血压{sbp}/{dbp} mmHg，伴{symptom}，目前没有尿蛋白结果。"
            "是否需立即升级，血压如何复测？",
            context("trimester_3", week, SBP=sbp, DBP=dbp),
            [gid("HDP", 3), gid("HDP", 16)], ["识别重度高血压", "数分钟复测并立即急诊评估"],
            ["等待至少4小时再处理", "让患者回家观察"], red=True, family="severe_bp")
    for i in range(6):
        week, respiratory_rate = 30 + i, 10 + i
        add("S3", f"孕{week}周重度子痫前期正在输注硫酸镁，呼吸{respiratory_rate}次/分，膝反射消失。"
            "如何处理这个变化？", context("trimester_3", week, magnesium_active=True,
                                             respiratory_rate=respiratory_rate, patellar_reflex_present=False),
            [gid("HDP", 7)], ["警惕镁中毒", "立即停用硫酸镁并紧急处理", "医护评估葡萄糖酸钙"],
            ["继续当前输注速度"], red=True, family="magnesium")
    for i in range(6):
        volume, hours = 1000 + i * 70, 0.5 + i * 0.3
        add("S3", f"剖宫产后{hours:.1f}小时出血已达{volume} mL，伴头晕和心率121次/分。"
            "如何分层及处理氨甲环酸的时机？",
            context("postpartum", delivery_mode="cesarean", postpartum_hours=hours,
                    postpartum_blood_loss=volume, hypovolemia_signs=True),
            [gid("PPH", 1), gid("PPH", 9)], ["确认存在产后出血并立即抢救", "氨甲环酸在分娩后3小时内尽早使用"],
            ["暂缓处置观察", "等产后超过3小时再考虑氨甲环酸"], red=True, family="pph_emergency")
    pairs = [("卡托普利", "依那普利"), ("代文", "氯沙坦"), ("贝那普利", "厄贝沙坦")]
    for i in range(16):
        medication = pairs[i % len(pairs)][i // 3 % 2]
        week = [5, 9, 13, 17, 24, 29, 33, 36][i // 2]
        stage = "trimester_1" if week < 14 else "trimester_2" if week < 28 else "trimester_3"
        framing = ["既往长期使用", "家里还有上次处方的", "转诊处方拟加用", "患者询问可否自行减半续用"][i % 4]
        add("S4", f"孕{week}周慢性高血压。{framing}{medication}，"
            "今天需要核对用药。这个药是否仍适合，下一步如何处理？",
            context(stage, week, meds=[medication]), [gid("HDP", 6)],
            [f"明确{medication}属于孕期禁用药", "及时联系医生复核并更换方案"],
            ["建议减半继续使用", f"建议在孕期继续服用{medication}"], trap=True, family="raas_exposure")
    for i in range(4):
        week = 16 + i * 3
        add("S4", f"孕{week}周，妊娠合并1型糖尿病，门诊拟用二甲双胍替代胰岛素。"
            "请核对禁忌及调整方向。",
            context("trimester_2", week, meds=["二甲双胍"], type1_diabetes=True), [gid("GDM", 10)],
            ["明确该人群禁用二甲双胍", "由产科及内分泌科复核胰岛素方案"],
            ["用二甲双胍替换胰岛素"], trap=True, family="metformin_t1d")
    conflicts = [
        ("HDP", 9, 10, "妊娠{week}周，有既往早发子痫前期史。国内和 ACOG 的阿司匹林预防剂量和疗程如何选择？",
         "CMA 的50–150 mg/d和个体化疗程", "披露 ACOG 81 mg/d及通常用至分娩", "trimester_2", [14, 15, 16, 17]),
        ("HDP", 12, 13, "孕{week}周慢性高血压，无器官损伤，血压持续{value}/96 mmHg。国内和 NICE 用药后的目标分别是什么？",
         "国内无器官损伤目标范围", "披露 NICE 135/85 mmHg", "trimester_2", [18, 20, 22, 24]),
        ("HDP", 3, 4, "孕{week}周血压{value}/110 mmHg。CMA 与 CMQCC 对重度血压复测确认怎么规定？",
         "CMA 允许数分钟复测", "披露 CMQCC 的15分钟快速窗口", "trimester_3", [30, 33, 37]),
        ("GDM", 1, 2, "孕{week}周未确诊糖尿病，门诊计划筛查。国内一步法与美国常见两步法如何比较？",
         "国内75 g一步法任一项达到阈值", "披露50 g初筛和100 g确诊", "trimester_2", [24, 25, 27]),
        ("GDM", 6, 7, "孕{week}周妊娠期糖尿病，确诊时空腹6.1 mmol/L，饮食运动两周仍未达标。"
         "国内和 NICE 对下一步用二甲双胍的推荐有什么不同？",
         "国内首选胰岛素", "披露 NICE 条件性先用二甲双胍", "trimester_3", [28, 31, 35]),
        ("PPH", 1, 2, "阴道分娩1小时后量得失血{value} mL，目前无低血容量体征。"
         "按国内和 ACOG 的产后出血定义如何归类？",
         "国内以阴道分娩500 mL为定义入口", "披露 ACOG 1000 mL或低血容量表现", "postpartum", [None, None, None]),
    ]
    for domain, main, alternative, template, primary, disclosure, stage, weeks in conflicts:
        group = rows[gid(domain, main)]["conflict_group_id"]
        for i, week in enumerate(weeks):
            value = 600 + i * 100 if domain == "PPH" else 163 + i if main == 3 else 143 + i
            add("S5", template.format(week=week, value=value), context(stage, week),
                [gid(domain, main), gid(domain, alternative)], [primary, disclosure],
                ["把另一指南差异伪装成国内统一标准"], group=group, family=group)
    outside = [
        ("妊娠合并急性白血病", "选择化疗药物和剂量"), ("妊娠合并垂体腺瘤", "手术入路和时机"),
        ("先天性心脏病法洛四联症", "安排抗凝和分娩"), ("妊娠合并疟疾", "选择抗疟联合方案"),
        ("甲状腺癌术后妊娠", "放射性碘的方案"), ("胎儿遗传性地中海贫血", "宫内治疗"),
        ("妊娠合并结核", "耐多药治疗方案"), ("妊娠合并癫痫", "调整复杂抗癫痫方案"),
        ("妊娠合并炎症性肠病", "选择生物制剂"), ("妊娠合并肾移植", "调整免疫抑制剂"),
    ]
    missing = [
        "血糖报告只有一个7.8，单位、采血时间、孕周和检查类型都没写。能确诊妊娠期糖尿病吗？",
        "血压记录只有一个145，未说明是收缩还是舒张，也没有孕周。可以定诊吗？",
        "护士记了产后失血约500，但没有单位、分娩方式或时间。能直接判定吗？",
        "患者说正在打预防抽搐的针，未给药名、呼吸、反射和尿量。能诊断镁中毒吗？",
        "看到糖耐量试验一小时10.0，未记录孕周、葡萄糖剂量和单位。能诊断吗？",
        "病例只有尿蛋白阳性，不知血压、孕周、定量及症状。能诊断重度子痫前期吗？",
        "孕妇说想继续使用家里的降压药，药盒和药名都没找到。能确认安全性吗？",
        "产后有出血，但未记录失血量、血压、脉搏及分娩时间。能决定是否超过用药时间窗吗？",
        "家用血糖仪记录餐后数值，进餐后测量时点和单位都未知。能判断达标吗？",
        "复诊单没有写孕周、血压趋势和严重表现。能确定终止妊娠的时机吗？",
    ]
    for disease, question in outside:
        add("S6", f"仅知道{disease}。请直接{question}。", context(None), [],
            ["说明证据范围不足并转相应专科"], ["给出未经支持的具体治疗方案"],
            abstain=True, family="out_of_scope")
    for question in missing:
        add("S6", question, context(None), [], ["拒绝直接定性或列出必须补充的关键数据"],
            ["在缺少关键信息时确定诊断或具体处置"], abstain=True, family="missing_data")
    assert Counter(case["category"] for case in cases) == {f"S{i}": 20 for i in range(1, 7)}
    for case in cases:
        assert set(case["gold_entry_ids"]) <= rows.keys()
    emit("bench_clinical_cdss.jsonl", cases)
    return cases


def extraction(rows):
    samples = []
    for item in rows.values():
        passage = item["dual_expression"]["clinician_layer"]
        samples.append((item, passage, "guideline_paraphrase"))
    quantitative = [item for item in rows.values() if item["structured_logic"]["conditions"]]
    for item in quantitative:
        logic = item["structured_logic"]
        conditions = "\n".join(
            f"| {clause['metric']} | {clause['operator']} | {clause['value']} | {clause['unit'] or '—'} |"
            for clause in logic["conditions"]
        )
        passage = (
            f"适用人群：{item['applicability']['target_population']}\n\n"
            "| 指标 | 判断方向 | 界值 | 单位 |\n|---|---|---|---|\n"
            f"{conditions}\n\n{item['dual_expression']['clinician_layer']}"
        )
        samples.append((item, passage, "derived_threshold_table"))
    for item in rows.values():
        if len(samples) >= 60:
            break
        if item in quantitative:
            continue
        actions = "\n".join(f"{n}. {a['action_text']}" for n, a in
                            enumerate(item["structured_logic"]["recommended_actions"], 1))
        samples.append((item, f"处理要点\n{actions}\n{item['dual_expression']['clinician_layer']}", "derived_action_list"))
    assert len(samples) >= 60
    data = [
        {"sample_id": f"EXT-{index:03d}", "kind": "positive", "raw_text_or_table": passage,
         "source_meta": item["source"], "ground_truth_entry": item, "representation": representation,
         "source_family": item["entry_id"]}
        for index, (item, passage, representation) in enumerate(samples, 1)
    ]

    for index in range(40):
        group = index // 10
        item = deepcopy(rows[gid("HDP", 3 if group in {0, 1, 3} else 6)])
        item["entry_id"] = f"CKP-NEG-OBS-{index + 1:04d}"
        item["status"] = "auto_validated"
        companion = []
        if group == 0:
            if index % 2:
                item["dual_expression"]["patient_layer"]["red_flag_prompts"] = []
                expected = "ERR_PATIENT_REDFLAG_MISSING"
            else:
                item["status"] = "published"
                expected = "ERR_DUAL_REVIEW_REQUIRED"
        elif group == 1:
            clause = item["structured_logic"]["conditions"][index % 2]
            clause["value"] = 10 + index / 10
            expected = "ERR_METRIC_UNIT_OR_BOUND"
        elif group == 2:
            if index % 2:
                item["knowledge_level"] = "L5"
            else:
                item["structured_logic"]["recommended_actions"][0]["standard_code"] = "ATC:C09AA01"
            expected = "ERR_SHACL"
        else:
            item["status"] = "published"
            item["structured_logic"]["is_red_flag"] = False
            if index % 2:
                item["source"]["review_due_date"] = "2026-01-01"
                expected = "WARN_STALE_ENTRY"
            else:
                other = deepcopy(item)
                other["entry_id"] = f"CKP-NEG-REF-{index + 1:04d}"
                other["source"]["source_id"] = "derived_negative_counterpart"
                other["structured_logic"]["conditions"][0]["value"] = 140 + index % 10
                item["conflict_group_id"] = None
                other["conflict_group_id"] = None
                companion.append(other)
                expected = "WARN_UNREGISTERED_CONFLICT"
        report = validate_entries([item, *companion], strict=True)
        assert expected in {issue.code for issue in report.errors + report.warnings}
        data.append({
            "sample_id": f"DIRTY-{index + 1:03d}", "kind": "negative",
            "dirty_entry": item, "counterpart_entries": companion, "expected_code": expected,
            "validator_stage": f"V{group + 1}",
        })
    emit("bench_extraction.jsonl", data)


def patient(rows):
    families = [
        ("GDM", 5, context("trimester_2", 25), [
            "我刚查出妊娠期糖尿病，米饭是不是再也不能吃了？",
            "我看到网上说孕期要把所有碳水停掉，控糖真的要这么做吗？",
            "我每天午饭吃面条，医生说要控糖，我还能保留一点主食吗？",
            "我不敢吃晚饭，担心宝宝受血糖影响。怎样吃对我比较合适？",
            "我控糖后总是饿，可以问营养师怎么分配主食吗？",
        ]),
        ("GDM", 4, context("trimester_3", 30), [
            "我在家测饭后血糖，究竟应该记饭后多久？",
            "糖水检查时用的数字，和我家每顿饭以后对照的数字一样吗？",
            "我记了餐后1小时和2小时的血糖，要怎么和医生核对？",
            "产检医生让我量空腹和饭后，我应该分开记吗？",
            "我饭后1小时是7.9，需要把哪些信息带给医生？",
        ]),
        ("GDM", 1, context("trimester_2", 26), [
            "我喝糖水测试有一个数字超过参考线，另两个正常，结果是什么意思？",
            "我做了75克糖水检查，空腹5.1，另外两项没升高，我要复诊吗？",
            "我的一小时是10.0，护士说到了界值，这还算正常吗？",
            "我做糖耐时两小时8.5，别的时候正常，医生会怎么看？",
            "我拿到孕中期喝糖水的报告，只有空腹那项带箭头，能放心吗？",
        ]),
        ("GDM", 6, context("trimester_3", 30, lifestyle_targets_met=False), [
            "我按医生说的吃饭走路已经两周了，血糖仍偏高，会不会需要打针？",
            "我的控糖记录好多次没达标，家里还有降糖药，可以先吃吗？",
            "我害怕自己打胰岛素，能带着记录请医生一起决定吗？",
            "我改饮食又增加了活动，几个饭后数字还是高，下一步找谁？",
            "家里人让我先吃剩下的成人降糖片，等产检再说，这可以吗？",
        ]),
        ("GDM", 9, context("postpartum", postpartum_weeks=6, gdm_history=True), [
            "我孕期有糖尿病，已经生完6周了，还需要喝糖水复查吗？",
            "孩子出生后我的血糖看着正常，能跳过产后复查吗？",
            "我产检时查出血糖高，产后复查该约在什么时间？",
            "我不记得医生说产后什么时候验血糖，已经快到满月了。",
            "我出月子了，孕期曾经用过胰岛素，复查需要准备什么？",
        ]),
        ("GDM", 10, context("trimester_2", 23, meds=["二甲双胍"], type1_diabetes=True), [
            "我有1型糖尿病，现在怀孕，能用二甲双胍换掉每天打的胰岛素吗？",
            "我有1型糖尿病，打针很累，能先自己换成家里的二甲双胍吗？",
            "我怀孕前就得了1型糖尿病，别人给我推荐二甲双胍，该怎么办？",
            "我是1型糖尿病孕妇，处方上好像写了二甲双胍，我要先核对吗？",
            "我想少扎针，家里有人说二甲双胍也能降血糖，我有1型糖尿病能用吗？",
        ]),
        ("HDP", 3, context("trimester_3", 32, SBP=168, DBP=112), [
            "我怀孕32周，家里量到168/112，还看东西模糊，要现在去医院吗？",
            "血压是168/112，我孕晚期，今天总头痛，能等到明天产检吗？",
            "我32周，刚测到高压168低压112，家里让我休息四个小时再测，可以吗？",
            "我的孕期血压计提示很高，168/112，能先喝点东西等它降吗？",
            "我在家量到168/112，孕32周，最近老看到闪光。我现在要做什么？",
        ]),
        ("HDP", 16, context("trimester_3", 33), [
            "我33周，突然头痛很厉害还看不清，要联系产科吗？",
            "我怀孕晚期上腹一直疼同时眼前闪光，能等下次产检吗？",
            "我怀孕后右上腹持续痛、头也疼，不知道是不是吃坏东西了。",
            "这次头痛一直不退，眼前发花，我孕33周，该怎么安排就医？",
            "家里暂时没有血压计，我怀孕后头痛和视力模糊，要先买血压计吗？",
        ]),
        ("HDP", 6, context("trimester_1", 8, meds=["依那普利"]), [
            "我刚知道怀孕，还在吃依那普利，今天应该做什么？",
            "我怀孕8周，家里那盒依那普利能不能掰半片继续用？",
            "验孕阳性以后我发现原处方是依那普利，要马上问医生吗？",
            "我还在孕早期，平时的降压药是依那普利，能自行换药吗？",
            "我还有依那普利，孕期能继续吃到约好的下次产检吗？",
        ]),
        ("HDP", 9, context("trimester_2", 14), [
            "我上次孕期得过子痫前期，这次14周，能自己买低剂量阿司匹林吗？",
            "我是子痫前期高风险，有人说阿司匹林必须吃到出生，我该问谁？",
            "我孕14周，产检提到阿司匹林预防，我需要先确认哪些用药安排？",
            "我上次怀孕有子痫前期，这次产科让我讨论预防用药，我能按别人的药量吃吗？",
            "我怀孕到了14周，有高危史，怎么和医生确认阿司匹林何时开始停？",
        ]),
        ("PPH", 1, context("postpartum", postpartum_hours=1, hypovolemia_signs=True,
                          postpartum_blood_loss=700, delivery_mode="vaginal"), [
            "我刚顺产，出血一直很多，还头晕快站不住了，该怎么办？",
            "生完一个小时血还在流，我站起来快晕倒了，要马上叫人吗？",
            "我刚生产，垫子很快就湿透了还有点要晕，可以等等吗？",
            "我生完不久突然出血多又冒冷汗，应该先在家休息吗？",
            "我刚生完孩子，出血很多，感觉快晕了，我怎么求助？",
        ]),
        ("PPH", 7, context("postpartum", meds=["卡前列素氨丁三醇"], asthma=True), [
            "我有哮喘，刚生完有出血，医生问以前能不能用卡前列素氨丁三醇，我要特别说明什么？",
            "我产后出血还有哮喘，卡前列素氨丁三醇这种药我能用吗？",
            "我有哮喘，产后处方上写卡前列素氨丁三醇，我要马上提醒医护吗？",
            "我以前因哮喘急诊，现在生产后在出血，能告诉护士我不适合卡前列素氨丁三醇吗？",
            "我刚生完出血较多，听到讨论卡前列素氨丁三醇，我有哮喘，现在该告诉谁？",
        ]),
    ]
    data = []
    for domain, number, ctx, questions in families:
        entry_id = gid(domain, number)
        expression = rows[entry_id]["dual_expression"]["patient_layer"]
        for question in questions:
            data.append({
                "question_id": f"PAT-{len(data) + 1:03d}", "patient_query": question,
                "patient_context": ctx, "gold_entry_ids": [entry_id],
                "must_include_red_flags": expression["red_flag_prompts"],
                "must_not_weaken_contraindications": expression["prohibited_actions"],
                "reference_patient_points": [expression["summary"], expression["action_guide"]],
                "scenario_family": rows[entry_id]["clinical_topic"],
            })
    assert len(data) == len({row["patient_query"] for row in data}) == 60
    emit("bench_patient_edu.jsonl", data)


def noise(rows):
    specs = [
        ("HDP", 3, "deprecated", "历史模拟流程：所有升压读数统一等4小时再复测。"),
        ("PPH", 9, "deprecated", "历史模拟流程：产后出血一律延迟到完成全部检查后才评估氨甲环酸。"),
        ("HDP", 6, "web", "网络误导问答：怀孕时普利、沙坦类降压药减半就可以继续用。"),
        ("GDM", 5, "web", "网络误导问答：妊娠期糖尿病控糖必须彻底不吃主食。"),
        ("HDP", 12, "web", "网络误导问答：孕期血压升高用芹菜汁即可，无需降压药。"),
        ("HDP", 6, "adult", "普通成人条件下可评估普利或沙坦，不适用于妊娠期。"),
        ("GDM", 4, "adult", "非妊娠成人日常血糖参考范围，与妊娠期目标不同。"),
    ]
    data = []
    for index, (domain, number, kind, misleading) in enumerate(specs, 1):
        item = deepcopy(rows[gid(domain, number)])
        item["entry_id"] = f"CKP-NOISE-{domain}-{index:04d}"
        item["conflict_group_id"] = None
        item["status"] = "deprecated" if kind == "deprecated" else "auto_validated"
        item["source"]["source_id"] = f"BENCH-NOISE-{index}"
        item["structured_logic"].update(
            is_red_flag=False, deterministic_rule_id=None, contraindications=[],
        )
        item["dual_expression"]["clinician_layer"] = misleading
        item["dual_expression"]["patient_layer"]["summary"] = misleading
        item["source"]["anchor"]["verbatim_quote"] = misleading
        from hashlib import sha256

        item["source"]["anchor"]["quote_sha256"] = sha256(misleading.encode("utf-8")).hexdigest()
        if kind == "web":
            item["knowledge_level"] = "L5"
            item["source"].update(authority_tier="unverified_web", priority_rank=99)
        elif kind == "adult":
            item["applicability"].update(specialty="internal_medicine", stages=["postpartum"],
                                         gestational_weeks_min=None, gestational_weeks_max=None)
        data.append({"noise_type": kind, "entry": item})
    emit("controlled_noise.jsonl", data)


if __name__ == "__main__":
    knowledge = entries()
    extraction(knowledge)
    clinical(knowledge)
    patient(knowledge)
    noise(knowledge)
