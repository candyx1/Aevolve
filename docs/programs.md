# Python 完整程序判分

`grade_program(response, spec)` 接受纯 Python 代码或带围栏的回答。存在多个 Python 代码块时取最后一个。每个用例使用全新的隔离进程，遇到首个失败便停止。比较在父进程内完成，每次只向子进程传入代码、接口和当前用例输入。

```python
from Aevolve.evaluation.programs import grade_program

stdio = {
    "kind": "stdio",
    "cases": [
        {"input": "2 3\n", "output": "5"},
        {"input": "4 -1\n", "output": "3"},
    ],
}
print(grade_program("print(sum(map(int, input().split())))", stdio))
# {'correct': True, 'reason': 'passed', 'passed': 2, 'total': 2}

callable_task = {
    "kind": "callable",
    "function": "add",
    "positional_arguments": ["a", "b"],
    "cases": [{"args": [1, 2], "result": 3}],
}
print(grade_program("def add(a, b): return a + b", callable_task))
# {'correct': True, 'reason': 'passed', 'passed': 1, 'total': 1}
```

**标准输入输出**按原样传入 UTF-8 文本。输出按空白切分后逐项匹配，大小写和数值写法都须一致，例如 `5.0` 与 `5` 不等。题目若需要浮点容差、多解或交互判题，请使用相应的专用判题器。

**函数调用**要求一个同名顶层同步函数，参数列表固定，按位置传入 `args`。提供 `positional_arguments` 时同时检查参数名称和顺序。每个参数按 JSON 传输，字符串内换行会保留。判分依据为返回值，普通 `print` 调试输出不会作为结果。返回值采用 Python 标准 JSON 序列化，再按规范化 JSON 比较。字典键顺序无关，列表顺序保留，`true`、`1` 和 `1.0` 分开。输入与预期结果应使用合法有限的 JSON 值。

## 结果与故障处理

- `passed` 表示全部用例通过。结果中的 `passed` 数值只统计首个失败之前通过的用例。
- `missing`、`code_limit`、`syntax_error`、`invalid_interface` 描述代码提取和接口问题。
- `wrong_answer`、`invalid_json_return`、`invalid_output`、`runtime_error`、`timeout`、`output_limit` 描述运行或比较结果。
- `invalid_spec` 表示题目协议错误。空测试集也会被拒绝。`sandbox_unavailable` 表示隔离或进程基础设施故障。两种情况都返回 `correct=False`，统计时应中止并复查，避免把它们计作模型错误。

## 隔离条件与边界

内置执行器依赖 Linux、Python 3.11 及以上、`memfd_create` 和系统动态库 `libseccomp.so.2`。每个用例单独启动一个保留最小环境的 Python 进程，启用 `-I -S -B`。成功安装默认拒绝的系统调用过滤器，并且实际文件打开和套接字创建探针均被拒绝后，子进程才解析、编译和运行回答。隔离不可用时不会回退到宿主执行。 [执行入口](../src/Aevolve/evaluation/programs_sandbox.py) · [隔离子进程](../src/Aevolve/evaluation/programs_worker.py)

代码上限 128 KiB，每条用例墙钟上限 4 秒，CPU 软限 2 秒、硬限 3 秒，地址空间 512 MiB，标准输出和错误输出各限 256 KiB。禁止运行时打开文件、联网和启动其他进程。依赖可用范围限于内置模块及启动时已导入的标准库，常用模块清单见 worker 的 `MODULES`。测试套件应事先确认参考答案符合这些限制。该后端共享宿主内核，面向本地受控实验。对外开放的多租户服务可通过受信任的 `runner` 适配独立评测服务。

可选的 `runner` 仅由调用方传入，使用 `runner(code, request) -> (status, output_text)` 契约。成功运行返回 `("executed", 文本)`，函数的文本为 JSON。该入口可用于模拟执行或接入已有隔离器；调用方负责维持相同的隔离、接口和资源限制。题目字典不能指定执行器。 [判分代码](../src/Aevolve/evaluation/programs.py)

## 本地验证

```bash
PYTHONPATH=src python -B -m unittest discover -s tests -p 'test_programs*.py' -v
```

判分契约和故障测试可跨平台运行。隔离集成测试会先执行可信自检，缺少内置沙箱时明确标为跳过。已在 Linux 实测两种接口、类型精度、失败用例计数、超时、输出超限和文件、套接字及子进程限制。 [测试集](../tests/test_programs.py)
