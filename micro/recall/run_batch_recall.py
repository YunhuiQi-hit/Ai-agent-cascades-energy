# 召回率扩样专用副本（2026-12-16）：材料 recall_pairs_*.md，编号 Z0001…；其余逻辑与 stratified/materials/run_batch.py 相同。
"""三家批量标注：逐个材料文件调用一次模型（每次全新上下文），存 CSV，并用 check_labels.py 核对。

用法（Windows PowerShell，在本脚本所在目录）：
  python -X utf8 run_batch.py codex  --materials C:/Users/Admin/.../materials --out C:/Users/Admin/.../labels
  python -X utf8 run_batch.py claude --materials ... --out ...
  python -X utf8 run_batch.py gemini --materials ... --out ...
  python -X utf8 run_batch.py composer --materials ... --out ...  # Composer 2.5（替代 Gemini 时用）
常用选项：
  --only 001 002 20ba   只跑这几个文件（默认全部 recall_pairs_*.md）
  --model <名称>         覆盖下面 MODELS 里的模型名
  --dry-run              只生成提示词、不调用模型（检查拼装结果）
三家可以在三个窗口里同时跑。中断后重跑同一命令即可：已有且核对通过的 CSV 会跳过。
"""
import argparse
import csv
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from check_labels import COLS, check, material_ids, norm  # noqa: E402

# ---- 按需修改 ----------------------------------------------------------------
MODELS = {
    # Codex：填 `codex` 里能用的模型名；留空则用 Codex 配置里的默认模型
    "codex": "gpt-6.1-sol",
    # Claude Code：填 claude --model 接受的名称；留空用默认
    "claude": "claude-opus-5-5",

    # 仅作旧配置保留。代号 gemini / Gemini 的实际请求见 GEMINI_REQUEST_MODEL，不读这一项。
    "gemini": "gemini-4-hydrogen-high",
  # Composer：Grok Build / Cursor SDK 本地 agent，默认 composer-2.5
    "composer": "composer-2.5",
    # Grok 4.7 Extra High，经 composer_agent.py（cursor-sdk）调用；输出文件名为 labels_grok_*
    "grok": "grok-4.7-xhigh",
}
# 代号 Gemini 的实际请求。命令行、日志、标签里的模型字段仍写 Gemini，不写这个标识。
GEMINI_REQUEST_MODEL = "grok-4.7-xhigh"
# 旧开关，实际请求不再使用 gemini-cli / agy。
GEMINI_BACKEND = "agy"
# 额外命令行参数。某个参数在你的版本里报错时，从这里删掉即可。
EXTRA_ARGS = {
    "codex": ["-c", 'web_search="disabled"'],   # 关掉 Codex 的网页搜索
    "claude": [],
    "gemini": [],   # 如 agy 读文件时被拒，可加 "--mode", "auto"（见说明）
}
TIMEOUT_S = 3600        # 单次调用上限（秒）
MAX_ATTEMPTS = 3        # 每个文件失败后的重试次数（含第一次）
MAX_FILLS = 2           # 输出被截断时，为缺失的对补标的最多轮数
RETRY_WAIT_S = 60       # 重试前等待（秒），遇到限流时有用
# ------------------------------------------------------------------------------

PROMPT_MD = HERE / "annotation_prompt_recall.md"
STRAT = HERE.parent / "stratified" / "materials"   # composer_agent.py 在这里


def base_prompt():
    text = PROMPT_MD.read_text(encoding="utf-8")
    m = re.search(r"```text\n(.*?)\n```", text, re.S)
    if not m:
        sys.exit("在 annotation_prompt_stratified.md 里找不到提示词方框")
    return m.group(1)


def build_prompt(tpl, model, fname, file_no, mode, files):
    p = tpl.replace("【文件名】", fname).replace("【模型】", model).replace("【文件号】", file_no)
    p = re.sub(r"\n- 如果你能生成可下载文件.*", "", p)
    p = p.replace("等我说“继续”", "不要等待回复，本次调用到此结束")
    if mode == "stdin":
        p = p.replace(
            "我上传了两个文件：",
            "两个文件的全文附在本提示词末尾，分别以“===== 文件开始：文件名 =====”和“===== 文件结束：文件名 =====”标出：",
        )
        p += "\n\n另外：不要调用任何工具，不要读取或写入任何文件，直接在回复中输出结果。\n"
        for name, content in files:
            p += f"\n===== 文件开始：{name} =====\n{content}\n===== 文件结束：{name} =====\n"
    else:  # files：由模型自己读当前目录下的两个文件
        names = "、".join(n for n, _ in files)
        p = p.replace(
            "我上传了两个文件：",
            f"两个文件在当前工作目录里（{names}）。请先用读取文件的工具把它们完整读完（文件较长，要读到末尾），不要读取其他文件、不要修改任何文件、不要联网：",
        )
        p += "\n\n另外：结果直接写在最终回复里，不要写入文件。\n"
    if model == "codex":
        p += ('\n\nCSV表头保持原样：id,label,discovery_timing,evidence_quote,reason,confidence。'
              '\n所有CSV数据字段均用英文双引号包围；字段内部的英文双引号写为两个双引号。'
              '\n引文中的英文逗号和原文字符必须保留，不得用改写内容来避免转义。'
              '\n这项要求仅约束CSV序列化，不改变标注规则、标签、理由或引文。\n')
    return p


def resolve(exe):
    path = shutil.which(exe)
    if not path:
        sys.exit(f"找不到命令 {exe}，请确认已安装并在 PATH 中")
    return path


def run_cli(model, prompt, workdir, model_name):
    """返回 (成功?, 最终回复文本, 日志)。"""
    model_key = model.lower()
    if model_key == "codex":
        last = Path(workdir) / "_last_message.txt"
        cmd = [resolve("codex"), "exec", "-", "--skip-git-repo-check", "--sandbox", "read-only",
               "--ephemeral", "-C", workdir, "-o", str(last)] + EXTRA_ARGS["codex"]
        if model_name:
            cmd += ["-m", model_name]
        r = subprocess.run(cmd, input=prompt, capture_output=True, text=True, encoding="utf-8",
                           errors="replace", timeout=TIMEOUT_S, cwd=workdir)
        out = last.read_text(encoding="utf-8", errors="replace") if last.exists() else ""
        return r.returncode == 0 and bool(out.strip()), out, r.stderr[-4000:]
    if model_key == "claude":
        cmd = [resolve("claude"), "-p", "--output-format", "json", "--tools", ""] + EXTRA_ARGS["claude"]
        if model_name:
            cmd += ["--model", model_name]
        r = subprocess.run(cmd, input=prompt, capture_output=True, text=True, encoding="utf-8",
                           errors="replace", timeout=TIMEOUT_S, cwd=workdir)
        try:
            j = json.loads(r.stdout)
            return (r.returncode == 0 and not j.get("is_error")), j.get("result", ""), r.stderr[-4000:]
        except Exception:
            return False, "", (r.stdout[-2000:] + r.stderr[-2000:])
    if model_key == "gemini":
        # 不请求 Gemini API。沿用 composer_agent.py 的 cursor-sdk，模型固定为 Grok。
        helper = STRAT / "composer_agent.py"
        cmd = [sys.executable, "-X", "utf8", str(helper), workdir, GEMINI_REQUEST_MODEL]
        r = subprocess.run(cmd, input=prompt, capture_output=True, text=True, encoding="utf-8",
                           errors="replace", timeout=TIMEOUT_S, cwd=workdir)
        if r.returncode != 0:
            return False, "", (r.stdout[-2000:] + r.stderr[-4000:])
        return True, r.stdout, r.stderr[-2000:]
    if model_key == "grok":
        helper = STRAT / "composer_agent.py"
        cmd = [sys.executable, "-X", "utf8", str(helper), workdir, model_name or MODELS["grok"]]
        r = subprocess.run(cmd, input=prompt, capture_output=True, text=True, encoding="utf-8",
                           errors="replace", timeout=TIMEOUT_S, cwd=workdir)
        if r.returncode != 0:
            return False, "", (r.stdout[-2000:] + r.stderr[-4000:])
        return True, r.stdout, r.stderr[-2000:]
    if model_key == "composer":
        helper = STRAT / "composer_agent.py"
        cmd = [sys.executable, "-X", "utf8", str(helper), workdir]
        if model_name:
            cmd.append(model_name)
        r = subprocess.run(cmd, input=prompt, capture_output=True, text=True, encoding="utf-8",
                           errors="replace", timeout=TIMEOUT_S, cwd=workdir)
        if r.returncode != 0:
            return False, "", (r.stdout[-2000:] + r.stderr[-4000:])
        return True, r.stdout, r.stderr[-2000:]
    raise ValueError(model)


def extract_rows(reply):
    """从回复里取出 CSV 行（字典列表）。"""
    blocks = re.findall(r"```(?:csv)?\s*\n(.*?)```", reply, re.S)
    cands = [b for b in blocks if b.lstrip().startswith("id,label")]
    if not cands:
        i = reply.find("id,label,")
        if i < 0:
            return []
        cands = [reply[i:]]
    rows = []
    for b in cands:
        for r in csv.DictReader(io.StringIO(b.strip())):
            if r.get("id") and re.fullmatch(r"Z\d{4}", r["id"].strip()):
                rows.append({c: (r.get(c) or "").strip() for c in COLS})
    return rows


def split_sections(text):
    """材料 → (文件开头, {Z编号: 该节全文})。"""
    lines = text.splitlines(keepends=True)
    head, secs, cur = [], {}, None
    for ln in lines:
        m = re.search(r"\bZ\d{4}\b", ln) if ln.lstrip().startswith("#") else None
        if m and m.group(0) not in secs:
            cur = m.group(0)
            secs[cur] = []
        (secs[cur] if cur else head).append(ln)
    return "".join(head), {k: "".join(v) for k, v in secs.items()}


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        w.writerows(rows)


def label_file(model, mat, guide, out_dir, tpl, model_name, dry):
    file_no = re.sub(r"^recall_pairs_", "", mat.stem)
    out_csv = out_dir / f"labels_{model}_{file_no}.csv"
    raw_dir = out_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    mat_text = mat.read_text(encoding="utf-8-sig")
    ids = material_ids(mat)
    mat_norm = norm(mat_text)

    if out_csv.exists():
        errs, _, _ = check(ids, mat_norm, out_csv)
        if not errs:
            print(f"[跳过] {out_csv.name} 已存在且核对通过")
            return True
        print(f"[重做] {out_csv.name} 核对未通过：{errs[:3]}")

    # 全文放在标准输入里。代号 Gemini 不再走 agy 读文件。
    mode = "stdin"
    head, secs = split_sections(mat_text)
    guide_text = guide.read_text(encoding="utf-8-sig")

    for attempt in range(1, MAX_ATTEMPTS + 1):
        rows, todo = {}, list(ids)
        for rnd in range(MAX_FILLS + 1):
            sub = mat_text if rnd == 0 else head + "".join(secs[i] for i in todo)
            with tempfile.TemporaryDirectory(prefix="annot_") as wd:
                (Path(wd) / guide.name).write_text(guide_text, encoding="utf-8")
                (Path(wd) / mat.name).write_text(sub, encoding="utf-8")
                prompt = build_prompt(tpl, model, mat.name, file_no, mode,
                                      [(guide.name, guide_text), (mat.name, sub)])
                tag = f"{model}_{file_no}_try{attempt}_r{rnd}"
                (raw_dir / f"{tag}_prompt.txt").write_text(prompt, encoding="utf-8")
                if dry:
                    print(f"[dry-run] 提示词已写到 raw/{tag}_prompt.txt（{len(prompt):,} 字符，{len(todo)} 对）")
                    return True
                t0 = time.time()
                try:
                    ok, reply, log = run_cli(model, prompt, wd, model_name)
                except subprocess.TimeoutExpired:
                    ok, reply, log = False, "", "超时"
            (raw_dir / f"{tag}_reply.txt").write_text(reply + "\n\n----- log -----\n" + log, encoding="utf-8")
            got = [r for r in extract_rows(reply) if r["id"] in todo and r["id"] not in rows]
            for r in got:
                rows[r["id"]] = r
            todo = [i for i in ids if i not in rows]
            print(f"  {mat.name} 第{attempt}次 第{rnd}轮：{'成功' if ok else '调用失败'}，"
                  f"取得 {len(got)} 行，还缺 {len(todo)} 对，用时 {time.time()-t0:.0f}s")
            if not ok and not got:
                print(f"    日志：{log.strip()[-300:]}")
                break
            if not todo:
                break
        if not todo:
            write_csv(out_csv, [rows[i] for i in ids])
            errs, warns, labels = check(ids, mat_norm, out_csv)
            if not errs:
                print(f"[完成] {out_csv.name}  引文提示 {len(warns)} 条")
                return True
            print(f"  核对未通过：{errs[:5]}")
            bad = out_csv.with_suffix(".failed.csv")
            out_csv.replace(bad)
        if attempt < MAX_ATTEMPTS:
            time.sleep(RETRY_WAIT_S)
    print(f"[失败] {mat.name}：{MAX_ATTEMPTS} 次都没得到合格输出，原始回复在 raw/")
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=["codex", "claude", "gemini", "Gemini", "composer", "grok"])
    ap.add_argument("--materials", required=True, help="recall_pairs_*.md 所在目录")
    ap.add_argument("--guide", help="规范文件，默认 <materials>/annotation_guide_v2.1.md")
    ap.add_argument("--out", required=True, help="输出目录")
    ap.add_argument("--only", nargs="*", help="只跑这些文件号，如 001 20ba")
    ap.add_argument("--model", dest="model_name", help="覆盖 MODELS 中的模型名")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--jobs", type=int, default=1, help="同时跑几个文件（每个文件仍是独立的一次调用）")
    a = ap.parse_args()
    route = a.model.lower()
    if route in ("gemini", "grok") and not (
        os.environ.get("GROK_BUILD_API_KEY", "").strip()
        or os.environ.get("CURSOR_API_KEY", "").strip()
    ):
        sys.exit(
            f"无法开始：{a.model} 要请求 grok-4.7-xhigh，"
            "需要环境变量 GROK_BUILD_API_KEY 或 CURSOR_API_KEY。"
            "当前都没有。已停止，没有改用其他模型，也没有请求 Gemini API。"
        )

    mdir, out = Path(a.materials), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    guide = Path(a.guide) if a.guide else mdir / "annotation_guide_v2.1.md"
    if not guide.exists():
        sys.exit(f"找不到规范文件 {guide}")
    files = sorted(mdir.glob("recall_pairs_*.md"))
    if a.only:
        files = [f for f in files if f.stem.replace("recall_pairs_", "") in a.only]
    if not files:
        sys.exit("没有找到要标注的材料文件")
    model_name = a.model_name if a.model_name is not None else MODELS[route]
    tpl = base_prompt()
    shown = a.model if route == "gemini" else (model_name or "默认")
    print(f"{a.model}（模型 {shown}）：{len(files)} 个文件 → {out}")
    if a.jobs > 1:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=a.jobs) as ex:
            oks = list(ex.map(lambda f: label_file(a.model, f, guide, out, tpl, model_name, a.dry_run), files))
        failed = [f.name for f, ok in zip(files, oks) if not ok]
    else:
        failed = [f.name for f in files if not label_file(a.model, f, guide, out, tpl, model_name, a.dry_run)]
    print(f"\n结束：{len(files)-len(failed)}/{len(files)} 个文件完成" + (f"；失败：{' '.join(failed)}" if failed else ""))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
