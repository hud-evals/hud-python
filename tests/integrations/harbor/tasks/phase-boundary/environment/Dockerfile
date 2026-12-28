FROM debian:bookworm-slim
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl python3
WORKDIR /app
ENV IMAGE_ONLY=present
COPY entrypoint.sh /usr/local/bin/start-harbor-environment
RUN chmod +x /usr/local/bin/start-harbor-environment
ENTRYPOINT ["/usr/local/bin/start-harbor-environment"]
