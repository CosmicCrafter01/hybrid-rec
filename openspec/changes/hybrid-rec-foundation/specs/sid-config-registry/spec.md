## ADDED Requirements

### Requirement: SID 配置以文件声明
系统 SHALL 以 YAML 声明 SID 码本配置(`codebook_size` / `n_levels` / `commitment` 等),
并提供注册表按名加载。

理由:"SIDA 的离线诊断能筛出好配置"这一主张,只有在下游对同样的 A/B 配置跑出对照时
才可被证伪。配置若散落在代码里或命令行参数里,对照实验无处安放、也无法复现。

#### Scenario: 按名加载
- **WHEN** 以名称 `sid_a` 加载配置
- **THEN** SHALL 返回该 YAML 声明的完整配置对象

#### Scenario: 未知配置名
- **WHEN** 加载不存在的配置名
- **THEN** SHALL 抛出错误并列出可用配置名(而非静默回退到默认值)

### Requirement: A/B 配置成对存在
仓库 SHALL 至少提供两个配置:一个 SIDA 诊断判"好"(`sid_a`),一个判"差"(`sid_b`)。

理由:少于两个就没有对照,"离线指标能筛配置"是空口。这是能验证筛选器的**最小**实验。

#### Scenario: 配置自述诊断预期
- **WHEN** 读取任一 A/B 配置
- **THEN** 配置 SHALL 含 `sida_verdict` 字段(`good` / `bad`)记录离线诊断的预判
- **AND** SHALL 含 `verdict_basis` 字段说明该预判基于哪些离线指标

#### Scenario: 预判不得被当作结果
- **WHEN** 配置声明 `sida_verdict: good`
- **THEN** 该字段 SHALL 仅表达**预判**,系统 SHALL NOT 据此调整下游评测或排序
- **AND** 下游是否验证了该预判,SHALL 由实验报告回答,不得由配置文件宣称
