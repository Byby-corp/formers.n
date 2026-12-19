FROM ubuntu:24.04
LABEL org.opencontainers.image.source="https://github.com/byby-corp/formers.n"
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates glslc libvulkan1 libgomp1 \
    && rm -rf /var/lib/apt/lists/*
COPY linux/ /opt/formers/
ENV PATH="/opt/formers/bin:${PATH}"
WORKDIR /work
ENTRYPOINT ["formers-cli"]
CMD ["--help"]
