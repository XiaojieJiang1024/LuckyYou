from __future__ import annotations

import json
import re
from collections.abc import Iterator, Mapping
from typing import Any

GANZHI_RE = re.compile(r"[甲乙丙丁戊己庚辛壬癸][子丑寅卯辰巳午未申酉戌亥]")
YEAR_RE = re.compile(r"(?<!\d)((?:19|20|21)\d{2})(?!\d)")

SANHE: dict[str, set[str]] = {
    "亥卯未三合木局": {"亥", "卯", "未"},
    "寅午戌三合火局": {"寅", "午", "戌"},
    "巳酉丑三合金局": {"巳", "酉", "丑"},
    "申子辰三合水局": {"申", "子", "辰"},
}

SANHUI: dict[str, set[str]] = {
    "寅卯辰三会木方": {"寅", "卯", "辰"},
    "巳午未三会火方": {"巳", "午", "未"},
    "申酉戌三会金方": {"申", "酉", "戌"},
    "亥子丑三会水方": {"亥", "子", "丑"},
}

SPECIAL_GROUPS: dict[str, dict[str, set[str]]] = {
    "四墓库": {"辰戌丑未四墓库": {"辰", "戌", "丑", "未"}},
    "四驿马": {"寅申巳亥四驿马": {"寅", "申", "巳", "亥"}},
    "四桃花": {"子午卯酉四桃花": {"子", "午", "卯", "酉"}},
}

FOUR_PILLAR_KEYS = {
    "八字",
    "四柱",
    "原局四柱",
    "命盘四柱",
    "bazi",
    "fourpillars",
    "four_pillars",
    "pillars",
}

PILLAR_KEYS = {
    "年": {"年柱", "年干支", "yearpillar", "year_pillar"},
    "月": {"月柱", "月干支", "monthpillar", "month_pillar"},
    "日": {"日柱", "日干支", "daypillar", "day_pillar"},
    "时": {"时柱", "時柱", "时干支", "時干支", "hourpillar", "hour_pillar"},
}


def _decode_json_recursively(value: Any) -> Any:
    if isinstance(value, str):
        text = value.strip()
        if text and text[0] in "[{":
            try:
                return _decode_json_recursively(json.loads(text))
            except json.JSONDecodeError:
                return value
        return value
    if isinstance(value, Mapping):
        return {str(k): _decode_json_recursively(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_decode_json_recursively(v) for v in value]
    return value


def _normalize_key(key: Any) -> str:
    return str(key).strip().replace(" ", "").replace("_", "").lower()


def _first_ganzhi(value: Any) -> str | None:
    if isinstance(value, str):
        match = GANZHI_RE.search(value)
        return match.group(0) if match else None
    if isinstance(value, Mapping):
        stem = value.get("天干") or value.get("stem") or value.get("gan")
        branch = value.get("地支") or value.get("branch") or value.get("zhi")
        match = GANZHI_RE.search(f"{stem or ''}{branch or ''}")
        if match:
            return match.group(0)
        for nested in value.values():
            found = _first_ganzhi(nested)
            if found:
                return found
    if isinstance(value, list):
        for nested in value:
            found = _first_ganzhi(nested)
            if found:
                return found
    return None


def _find_named_pillar(value: Any, aliases: set[str]) -> str | None:
    normalized_aliases = {_normalize_key(item) for item in aliases}
    if isinstance(value, Mapping):
        for key, nested in value.items():
            if _normalize_key(key) in normalized_aliases:
                found = _first_ganzhi(nested)
                if found:
                    return found
        for nested in value.values():
            found = _find_named_pillar(nested, aliases)
            if found:
                return found
    elif isinstance(value, list):
        for nested in value:
            found = _find_named_pillar(nested, aliases)
            if found:
                return found
    return None


def _tokens_from_four_pillars(value: Any) -> list[str]:
    if isinstance(value, str):
        return GANZHI_RE.findall(value)
    if isinstance(value, list):
        tokens: list[str] = []
        for item in value:
            found = _first_ganzhi(item)
            if found:
                tokens.append(found)
        return tokens
    if isinstance(value, Mapping):
        named = [
            _find_named_pillar(value, PILLAR_KEYS["年"]),
            _find_named_pillar(value, PILLAR_KEYS["月"]),
            _find_named_pillar(value, PILLAR_KEYS["日"]),
            _find_named_pillar(value, PILLAR_KEYS["时"]),
        ]
        if all(named):
            return [str(item) for item in named]
        tokens: list[str] = []
        for nested in value.values():
            found = _first_ganzhi(nested)
            if found:
                tokens.append(found)
        return tokens
    return []


def _find_four_pillars(value: Any) -> list[str]:
    if isinstance(value, Mapping):
        for key, nested in value.items():
            if _normalize_key(key) in {_normalize_key(item) for item in FOUR_PILLAR_KEYS}:
                tokens = _tokens_from_four_pillars(nested)
                if len(tokens) >= 4:
                    return tokens[:4]

        named = [
            _find_named_pillar(value, PILLAR_KEYS["年"]),
            _find_named_pillar(value, PILLAR_KEYS["月"]),
            _find_named_pillar(value, PILLAR_KEYS["日"]),
            _find_named_pillar(value, PILLAR_KEYS["时"]),
        ]
        if all(named):
            return [str(item) for item in named]

        for nested in value.values():
            found = _find_four_pillars(nested)
            if found:
                return found
    elif isinstance(value, list):
        for nested in value:
            found = _find_four_pillars(nested)
            if found:
                return found
    return []


def _iter_bazi_tool_results(memory: list[dict[str, Any]]) -> Iterator[tuple[Any, Mapping[str, Any]]]:
    for item in memory:
        if not isinstance(item, Mapping) or item.get("动作") != "自动排盘":
            continue
        result = _decode_json_recursively(item.get("结果"))
        if not isinstance(result, Mapping):
            continue
        tool_results = result.get("tool_results", [])
        if not isinstance(tool_results, list):
            continue
        for execution in tool_results:
            if not isinstance(execution, Mapping):
                continue
            if str(execution.get("name", "")) != "BaziResult" or execution.get("error"):
                continue
            arguments = execution.get("arguments")
            if not isinstance(arguments, Mapping):
                arguments = {}
            yield execution.get("result"), arguments


def _extract_years_from_mapping(value: Mapping[str, Any], path: tuple[str, ...]) -> tuple[int | None, int | None]:
    start_year: int | None = None
    end_year: int | None = None

    for key, nested in value.items():
        normalized = _normalize_key(key)
        text = str(nested)
        years = [int(year) for year in YEAR_RE.findall(text)]

        if any(token in normalized for token in ("开始年", "起始年", "startyear", "fromyear", "交运年")) and years:
            start_year = years[0]
        elif any(token in normalized for token in ("结束年", "截止年", "endyear", "toyear")) and years:
            end_year = years[-1]
        elif any(token in normalized for token in ("年份", "年限", "起止", "范围", "period", "range")):
            if len(years) >= 2:
                start_year, end_year = years[0], years[-1]
            elif len(years) == 1 and start_year is None:
                start_year = years[0]

    if start_year is None or end_year is None:
        path_years: list[int] = []
        for part in path:
            path_years.extend(int(year) for year in YEAR_RE.findall(part))
        if len(path_years) >= 2:
            start_year = start_year or path_years[0]
            end_year = end_year or path_years[-1]

    if start_year is None or end_year is None:
        all_text = " ".join([*(str(part) for part in path), json.dumps(value, ensure_ascii=False, default=str)])
        all_years = [int(year) for year in YEAR_RE.findall(all_text)]
        if len(all_years) >= 2:
            start_year = start_year or all_years[0]
            end_year = end_year or all_years[-1]

    if start_year is not None and end_year is None:
        end_year = start_year
    if end_year is not None and start_year is None:
        start_year = end_year
    if start_year is not None and end_year is not None and start_year > end_year:
        start_year, end_year = end_year, start_year
    return start_year, end_year


def _extract_dayun_ganzhi(value: Mapping[str, Any]) -> str | None:
    priority_keys = (
        "大运干支",
        "大运",
        "运柱",
        "干支",
        "ganzhi",
        "pillar",
    )
    normalized_priority = [_normalize_key(key) for key in priority_keys]

    for priority in normalized_priority:
        for key, nested in value.items():
            if _normalize_key(key) == priority:
                found = _first_ganzhi(nested)
                if found:
                    return found

    for nested in value.values():
        if isinstance(nested, (str, Mapping)):
            found = _first_ganzhi(nested)
            if found:
                return found
    return None


def _walk(value: Any, path: tuple[str, ...] = ()) -> Iterator[tuple[tuple[str, ...], Any]]:
    yield path, value
    if isinstance(value, Mapping):
        for key, nested in value.items():
            yield from _walk(nested, (*path, str(key)))
    elif isinstance(value, list):
        for index, nested in enumerate(value):
            yield from _walk(nested, (*path, str(index)))


def _extract_dayun_periods(bazi_result: Any) -> list[dict[str, Any]]:
    decoded = _decode_json_recursively(bazi_result)
    periods: list[dict[str, Any]] = []
    seen: set[tuple[str, int, int]] = set()

    for path, node in _walk(decoded):
        if not isinstance(node, Mapping):
            continue
        path_text = "/".join(path)
        keys_text = "/".join(str(key) for key in node.keys())
        if "大运" not in path_text and "大运" not in keys_text:
            continue

        # 容器节点（例如 {"大运": [{...}, {...}]}）不是单个大运区间，
        # 否则会把多个区间错误合并成一个超长区间。
        if any(
            _normalize_key(key) == "大运" and isinstance(nested, (list, Mapping))
            for key, nested in node.items()
        ):
            continue

        ganzhi = _extract_dayun_ganzhi(node)
        start_year, end_year = _extract_years_from_mapping(node, path)
        if not ganzhi or start_year is None or end_year is None:
            continue

        signature = (ganzhi, start_year, end_year)
        if signature in seen:
            continue
        seen.add(signature)
        periods.append(
            {
                "ganzhi": ganzhi,
                "branch": ganzhi[1],
                "start_year": start_year,
                "end_year": end_year,
                "source_path": path_text,
            }
        )

    periods.sort(key=lambda item: (item["start_year"], item["end_year"], item["ganzhi"]))
    return periods


def _extract_liunian(memory: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for item in memory:
        if not isinstance(item, Mapping) or item.get("动作") != "具体流年":
            continue
        result = _decode_json_recursively(item.get("结果"))
        if not isinstance(result, list):
            continue
        for row in result:
            if not isinstance(row, Mapping):
                continue
            try:
                year = int(row.get("year"))
            except (TypeError, ValueError):
                continue
            ganzhi = _first_ganzhi(row.get("ganzhi"))
            if not ganzhi:
                continue
            rows.append({"year": year, "ganzhi": ganzhi, "branch": ganzhi[1]})
    rows.sort(key=lambda item: item["year"])
    return rows


def _dayun_for_year(periods: list[dict[str, Any]], year: int) -> dict[str, Any] | None:
    matches = [
        period
        for period in periods
        if period["start_year"] <= year <= period["end_year"]
    ]
    if len(matches) == 1:
        return matches[0]
    return None


def _check_groups(
    definitions: Mapping[str, set[str]],
    known_branches: set[str],
    *,
    dayun_known: bool,
) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for name, required in definitions.items():
        missing = sorted(required - known_branches)
        if not missing:
            status = "complete"
        elif dayun_known or len(missing) >= 2:
            status = "incomplete"
        else:
            # 大运地支未知且只差一支，未知的大运地支仍可能补齐，不能下结论。
            status = "unknown"
        result.append(
            {
                "name": name,
                "required": sorted(required),
                "status": status,
                "missing": missing,
            }
        )
    return result


def build_relation_evidence(memory: list[dict[str, Any]]) -> dict[str, Any]:
    """从工具 memory 生成可审计的组合核验结果。"""
    bazi_result: Any = None
    bazi_arguments: Mapping[str, Any] = {}
    for result, arguments in _iter_bazi_tool_results(memory):
        bazi_result = result
        bazi_arguments = arguments
        break

    original_pillars = _find_four_pillars(_decode_json_recursively(bazi_result)) if bazi_result is not None else []
    original_branches = [pillar[1] for pillar in original_pillars if len(pillar) == 2]
    day_master = original_pillars[2][0] if len(original_pillars) >= 3 else None
    dayun_periods = _extract_dayun_periods(bazi_result) if bazi_result is not None else []
    liunian_rows = _extract_liunian(memory)

    years: list[dict[str, Any]] = []
    for row in liunian_rows:
        dayun = _dayun_for_year(dayun_periods, row["year"])
        dayun_known = dayun is not None
        known_branches = set(original_branches)
        if dayun:
            known_branches.add(dayun["branch"])
        known_branches.add(row["branch"])

        categories: dict[str, list[dict[str, Any]]] = {
            "三合": _check_groups(SANHE, known_branches, dayun_known=dayun_known),
            "三会": _check_groups(SANHUI, known_branches, dayun_known=dayun_known),
        }
        for category, definitions in SPECIAL_GROUPS.items():
            categories[category] = _check_groups(
                definitions,
                known_branches,
                dayun_known=dayun_known,
            )

        years.append(
            {
                "year": row["year"],
                "liunian_ganzhi": row["ganzhi"],
                "liunian_branch": row["branch"],
                "dayun_ganzhi": dayun["ganzhi"] if dayun else None,
                "dayun_branch": dayun["branch"] if dayun else None,
                "dayun_data_complete": dayun_known,
                "known_branches": sorted(known_branches),
                "categories": categories,
            }
        )

    return {
        "policy": {
            "scope": "每个流年分别使用原局 + 该年大运 + 该年流年",
            "cross_year_accumulation": False,
            "only_complete_can_be_called_formed": True,
            "unknown_means_no_conclusion": True,
        },
        "birth_day": bazi_arguments.get("birth_day"),
        "original_pillars": original_pillars,
        "original_branches": original_branches,
        "day_master": day_master,
        "dayun_periods": dayun_periods,
        "years": years,
        "errors": [
            message
            for condition, message in (
                (not original_pillars, "未能从 BaziResult 识别原局四柱"),
                (not liunian_rows, "未找到具体流年工具结果"),
                (bool(liunian_rows) and not dayun_periods, "未能从 BaziResult 识别带公历起止年份的大运区间"),
            )
            if condition
        ],
    }


def _render_group_items(items: list[dict[str, Any]]) -> str:
    rendered: list[str] = []
    for item in items:
        status = item["status"]
        if status == "complete":
            rendered.append(f"{item['name']}：已集全")
        elif status == "incomplete":
            missing = "、".join(item["missing"])
            rendered.append(f"{item['name']}：未集全（缺{missing}）")
        else:
            missing = "、".join(item["missing"])
            rendered.append(f"{item['name']}：数据不足，不能下结论（当前缺{missing}且大运地支未知）")
    return "；".join(rendered)


def render_relation_evidence(evidence: Mapping[str, Any]) -> str:
    """把核验结果渲染成可直接附在最终回答中的 Markdown。"""
    lines = [
        "## 组合集全核验（程序计算）",
        "- 核验口径：每个流年单独使用“原局 + 当年大运 + 当年流年”，不跨年累计。",
    ]

    pillars = evidence.get("original_pillars") or []
    branches = evidence.get("original_branches") or []
    lines.append(f"- 原局四柱：{' '.join(map(str, pillars)) if pillars else '未识别'}")
    lines.append(f"- 原局地支：{'、'.join(map(str, branches)) if branches else '未识别'}")

    for error in evidence.get("errors") or []:
        lines.append(f"- 数据提醒：{error}。")

    for row in evidence.get("years") or []:
        dayun_text = row.get("dayun_ganzhi") or "未知"
        lines.append(
            f"### {row['year']}年 {row['liunian_ganzhi']}｜大运：{dayun_text}｜"
            f"已知地支：{'、'.join(row['known_branches'])}"
        )
        categories = row.get("categories") or {}
        for category in ("三合", "三会", "四墓库", "四驿马", "四桃花"):
            items = categories.get(category) or []
            lines.append(f"- **{category}**：{_render_group_items(items)}")

    return "\n".join(lines)