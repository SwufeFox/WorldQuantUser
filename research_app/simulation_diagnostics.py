"""Read-only explanations for resource errors in simulation receipts."""

from shlex import quote

import fastexpr_ast


def resource_limit(record, expression=None):
    """Explain a known platform resource error without inferring a hard limit."""
    raw = record.get("error") or ""
    receipts = [receipt for receipt in (record.get("multi_failure_evidence") or ())
                if "your simulation probably took too much resource" in (receipt.get("message") or "").lower()]
    if "your simulation probably took too much resource" not in raw.lower() and not receipts:
        return None
    details = {"platform_message": raw}
    if receipts:
        details["platform_receipts"] = receipts
        details["platform_message"] = receipts[0]["message"]
    if record.get("multi_failure_attribution") == "unattributed":
        message = "平台报告该批次有子任务可能资源超限，回执无法确认是否对应此臂。"
    else:
        message = "平台报告该仿真可能资源超限。平台未指出具体触发项。"
    expression = expression or record.get("expression")
    if expression:
        try:
            program = fastexpr_ast.parse_program(expression)
        except (fastexpr_ast.ParseError, RecursionError):
            pass
        else:
            fields = len(fastexpr_ast.field_names(program))
            operators = sum(isinstance(node, (fastexpr_ast.Call, fastexpr_ast.BinOp, fastexpr_ast.UnaryOp))
                            for node in program.walk())
            details.update(field_count=fields, operator_count=operators)
            message += f"该表达式使用 {fields} 个不同字段和 {operators} 次算子调用或运算。"
    command = (f"python research_cli.py lint --offline --expr={quote(expression)}" if expression
               else "python research_cli.py help lint")
    hint = f"{command}  # 逐项减少字段、简化算子链或缩短时间窗，每次只改一项后重试"
    return {"code": "SIMULATION_FAILED", "message": message, "hint": hint, "details": details}
