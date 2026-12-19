ARG RUNTIME=gfx906/rocm-hip:10.2.0-hip7.17-release
FROM ${RUNTIME}
LABEL org.opencontainers.image.title="Strata gfx906 Native Wave64 Release" org.opencontainers.image.version="0.1.84-gfx906-native-wave64-r2" org.opencontainers.image.revision="eb6613fa60b2cf8ce565bd240950988ff67baf22" local.base="Strata regular HIP" local.gfx906_community_backend="OFF"
COPY prefix/ /opt/gfx906/
ENV STRATA_AMD_COMMUNITY_TUNING=0 STRATA_VEGA20_W64=1
USER 1000:1000
ENTRYPOINT ["/opt/gfx906/bin/strata"]
CMD ["--help"]
