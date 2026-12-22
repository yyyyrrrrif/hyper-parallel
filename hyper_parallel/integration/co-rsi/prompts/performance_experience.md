## 目标

核对阶段证据并追加一条身份和生命周期字段准确的短期经验记忆。

## 任务

核对 CONTEXT 的 `record` 固定字段及 evidence 指向的 stage chat（如适用）、评测和阶段产物。有 chat 时从该 stage 的 chat 与证据中抽取经验；没有 chat 时只依据程序提供的结果事实总结，不推测不存在的对话。向 `experience_file` 的 `memories` 数组追加一条记忆。

注入的同名历史和上游记忆只提供背景；本次抽取以 `record.stage` 及其关联证据为准，不把其他阶段的改动、决策或验证结果归到本阶段。

若本阶段或本轮先前阶段使用了 `long_term` 经验，必须检查相应阶段记忆中的 lesson ID/version，并在本轮 `experience` 或 `decision` 字段中记录是否采用、采用或放弃的原因、适用条件是否匹配，以及观察结果支持、限制还是反驳该经验。未使用长期经验时写明不适用，不得把引用次数当作复现。

只总结，不修改源码或评测证据，不启动训练、评测或其他 Agent。区分实际交付与撤回尝试、事实与推测，保留证据局限。

## 产物

[
  {
    "path": "experience.json",
    "scope": "workspace",
    "description": "保留文件级 context 与已有 memories，末尾追加且只追加一个对象。原样保留 record 中所有程序固定字段，包括 stage、run_id、session_id、status、started_at、duration_s、attempt_id、parent_id、candidate_id、evaluation_id、result_summary 和 evidence，禁止改写。补充七个非空中文字段：reference 说明证据来源和不确定性；change 说明实际改动及前后行为；expectation 还原事前预期，未知则注明；actual 记录本阶段观察结果，评测阶段比较正式指标；experience 总结有效条件和可复用教训；decision 说明本阶段决策及理由；limitations 说明证据缺口和适用边界。不得从结果倒推预期或编造证据。通过同目录临时文件原子替换。",
    "checks": ["experience_history"]
  }
]
