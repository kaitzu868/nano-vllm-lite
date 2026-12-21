set -u
export PATH=/root/miniconda3/bin:/usr/local/cuda-12.1/bin:$PATH
export CUDA_HOME=/usr/local/cuda-12.1
unset NVCC_THREADS 2>/dev/null || true
P=/root/miniconda3/bin/python

echo "=== 清理旧的 nvcc / 构建进程 $(date +%H:%M:%S) ==="
pkill -9 -f "setup.py build_ext" 2>/dev/null || true
pkill -9 -f "nvcc" 2>/dev/null || true
pkill -9 -f "cicc" 2>/dev/null || true
sleep 5
echo "残留 nvcc: $(ps -eo args= | grep -c '[n]vcc')"
echo "残留 python build: $(ps -eo args= | grep -c '[s]etup.py build_ext')"

cd /root/fa_dl/flash_attn-2.6.3 || exit 1
rm -rf build
echo "=== build 目录已清空 ==="

export MAX_JOBS=10
export FLASH_ATTENTION_FORCE_BUILD=TRUE

echo "=== 开始构建 MAX_JOBS=10 仅 sm_80 $(date +%H:%M:%S) ==="
$P setup.py build_ext --inplace -j 10 > /root/fa_build.log 2>&1
RC=$?
echo "=== 退出码 $RC $(date +%H:%M:%S) ==="
grep -c "Killed" /root/fa_build.log || true
tail -4 /root/fa_build.log
ls -la *.so 2>/dev/null
