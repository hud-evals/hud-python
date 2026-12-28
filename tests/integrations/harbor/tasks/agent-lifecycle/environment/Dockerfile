FROM debian:bookworm-slim
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl python3
RUN groupadd --gid 2000 worker && useradd --create-home --uid 1000 --gid 2000 agent
WORKDIR /app
ENV IMAGE_ONLY=present
RUN chown agent:worker /app
