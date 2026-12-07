# Our layer over the benchmark's golang base: the pinned Hugo clone of the
# viper-configuration skill, owned by an unprivileged user, as the harness does.
FROM ssb-golang:local
RUN useradd -m -s /bin/bash dev && mkdir -p /workspace && chown dev:dev /workspace
USER dev
ENV GOPATH=/home/dev/go
ENV PATH="/usr/local/go/bin:/home/dev/go/bin:${PATH}"
RUN git clone --depth 1 --filter=blob:none https://github.com/gohugoio/hugo /workspace/viper-configuration \
    && cd /workspace/viper-configuration \
    && git fetch --depth 1 origin 72b85d5f9c2d40c06b81d496cd3ccf1f2105c383 \
    && git checkout 72b85d5f9c2d40c06b81d496cd3ccf1f2105c383 \
    && go mod download
WORKDIR /workspace
CMD ["/bin/bash"]
