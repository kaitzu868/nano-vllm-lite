set -u
echo "===== 1. 仍在运行的进程 ====="
ps -eo pid,etime,cmd --sort=-etime | grep -E "nvcc|cicc|bench|python -m|build_ext" | grep -v grep | head -20
echo "--- (以上为空表示没有残留任务) ---"

echo
echo "===== 2. 产物清单 ====="
ls -lh /root/autodl-tmp/out/*.json 2>/dev/null | wc -l
echo "json 文件数（上行）"
du -sh /root/autodl-tmp/work/nano-vllm-lite 2>/dev/null

echo
echo "===== 3. 打包补丁与脚本 ====="
mkdir -p /root/bundle/scripts
cp /root/*.sh /root/bundle/scripts/ 2>/dev/null
cp /root/patch_knobs.py /root/bundle/scripts/ 2>/dev/null
mkdir -p /root/bundle/patched
cp /root/autodl-tmp/work/nano-vllm-lite/nano_vllm/engine/scheduler.py /root/bundle/patched/ 2>/dev/null
cp /root/autodl-tmp/work/nano-vllm-lite/benchmarks/level1_service.py /root/bundle/patched/ 2>/dev/null
tail -5 /root/fa_manual.log > /root/bundle/flash_attn_build_tail.log 2>/dev/null
tar czf /root/patches_bundle.tgz -C /root bundle 2>/dev/null
ls -lh /root/patches_bundle.tgz
echo "=== BUNDLE DONE ==="
