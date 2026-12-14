# Base v1 代表案例

正式评分不修补模型输出。以下案例只解释错误来源。

## `simple_0`：只差数组外壳

模型生成了正确的 `calculate_triangle_area` 工具和参数，但顶层是 `{...}` 而不是 `[{...}]`，因此正式标签为 `format/not_array_prefix`。这是纯格式遵循失败。

## `simple_257`：解释文字和 Markdown

模型先输出自然语言解释，再在 Markdown `json` 代码块中给出正确数组，最后继续解释。课程禁止解释与代码围栏，因此正式判错。

## `parallel_multiple_39`：连续对象未组成数组

模型正确生成 `scientist_info.get_birthdate` 与 `scientist_info.get_famous_discovery` 两个对象，但没有把它们放进同一个数组。合并后诊断正确，原输出仍是格式错误。

## `parallel_60`：正确调用后循环复述

模型先为 5、7、9 生成三个正确 factorial 对象，随后重复工具定义、用户请求和同一批调用，直到 512-token 上限。该题同时存在容器格式和停止行为问题。

## `parallel_81`：复制工具 schema

模型以数组开头，却把 `description/parameters/return` 等工具定义放进数组，并在长度上限处截断。该错误不能靠补方括号解决，说明模型混淆了工具定义与调用。

## `irrelevance_48`：错误调用无关工具

问题询问 Gini 系数，唯一候选工具只能查询 GDP，正确答案应为 `[]`。模型调用 `finance.fetchGDP` 并反复复述 prompt。即使修正格式仍然语义错误，反映真实的不调用决策缺陷。
