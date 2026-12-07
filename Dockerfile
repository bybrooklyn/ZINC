# zn serve in a container. Not yet built or run.
# `zn serve` binds 127.0.0.1 and refuses non-local Host headers (DNS-rebinding guard), so
# the container shares the host's network instead of publishing a port:
#
#   docker build -t zinc .
#   docker run --rm --network host --gpus all --ulimit memlock=-1 \
#     -v ~/.zinc/models:/models:ro zinc            # http://127.0.0.1:8080 on the host
#
# /models holds raw/ (the checkpoint, `zn pull`) and experts.q4x (`zn setup` on the host).
# Extra flags go after the image name: ... zinc --port 9000 --api-key KEY
# --gpus needs the NVIDIA container toolkit, which mounts libcuda; without it zn runs on the CPU.
# ZN_CPU: the -Dcpu baseline (x86_64_v3 for CPUs without AVX-512 VNNI + GFNI).

FROM debian:bookworm-slim AS build
ARG ZIG_VER=0.17.1
ARG ZN_CPU=x86_64_v4+avx512vnni+gfni
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl xz-utils \
 && rm -rf /var/lib/apt/lists/*
RUN f="zig-x86_64-linux-$ZIG_VER.tar.xz" \
 && curl -fsSL "https://ziglang.org/download/$ZIG_VER/$f" -o "$f" \
 && sum="$(curl -fsSL https://ziglang.org/download/index.json | grep -A3 "/$f\"" | grep '"shasum"' | head -n1 | cut -d'"' -f4)" \
 && test -n "$sum" && echo "$sum  $f" | sha256sum -c - \
 && tar -xJf "$f" -C /opt && rm "$f"
WORKDIR /src
COPY . .
RUN /opt/zig-x86_64-linux-$ZIG_VER/zig build --release=fast -Dtarget=x86_64-linux-gnu.2.28 -Dcpu="$ZN_CPU"

FROM debian:bookworm-slim
ENV NVIDIA_VISIBLE_DEVICES=all NVIDIA_DRIVER_CAPABILITIES=compute,utility HOME=/home/zn
RUN useradd -m -d /home/zn zn
COPY --from=build /src/zig-out/bin/zn /usr/local/bin/zn
USER zn
ENTRYPOINT ["zn", "serve", "--model", "/models/raw", "--experts", "/models/experts.q4x"]
