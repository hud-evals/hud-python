FROM debian:bookworm-slim
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl python3
WORKDIR /app
COPY entrypoint.sh /usr/local/bin/start-verifier-fixture
RUN chmod +x /usr/local/bin/start-verifier-fixture
ENTRYPOINT ["/usr/local/bin/start-verifier-fixture"]
