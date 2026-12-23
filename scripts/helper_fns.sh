

get_cuda_visible_devices() {
    if [ -z "$CUDA_VISIBLE_DEVICES" ]; then
        # If CUDA_VISIBLE_DEVICES is not set, count all available GPUs
        local gpu_count=$(nvidia-smi --list-gpus | wc -l)
    else
        # If CUDA_VISIBLE_DEVICES is set, count the number of comma-separated values
        local gpu_count=$(echo $CUDA_VISIBLE_DEVICES | tr ',' '\n' | wc -l)
    fi
    echo $gpu_count
}

find_free_port() {
    port=$(comm -23 <(seq 49152 65535 | sort) <(ss -Htan | awk '{print $4}' | cut -d':' -f2 | sort -u) | shuf | head -n 1)
    if ! ss -tan | grep -q ":$port "; then
        echo $port
    else
        find_free_port
    fi
}
