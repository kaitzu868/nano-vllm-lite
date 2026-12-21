cd /root/fa_dl/flash_attn-2.6.3 || exit 1
pkill -f "setup.py build_ext" 2>/dev/null
sleep 2
echo "=== 原始 setup.py 158-180 行 ==="
sed -n '158,180p' setup.py
echo
echo "=== 用 python 打补丁：去掉 sm_90 代码生成 ==="
/root/miniconda3/bin/python - <<'PY'
import re
p = "setup.py"
s = open(p).read()
pat = re.compile(
    r'\n(?P<ind>[ ]+)if bare_metal_version >= Version\("11\.8"\):\n'
    r'[ ]+cc_flag\.append\("-gencode"\)\n'
    r'[ ]+cc_flag\.append\("arch=compute_90,code=sm_90"\)'
)
s2, n = pat.subn(lambda m: "\n" + m.group("ind") + "pass  # patched: 仅生成 sm_80 代码（4090 为 sm_89，二进制兼容）", s)
print("替换处数:", n)
if n < 1:
    print("!! 未匹配，打印相关行：")
    for i, line in enumerate(s.splitlines(), 1):
        if "compute_90" in line or "11.8" in line:
            print(i, line)
    raise SystemExit(1)
open(p, "w").write(s2)
print("已写入")
PY
echo
echo "=== 补丁后 158-178 行 ==="
sed -n '158,178p' setup.py
