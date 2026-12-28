FROM gogost/gost:3.3.3@sha256:f266f957c6e4f8d433ed23202a5745fa4969d08f3f0ef034fb9357345e16ad67 AS gost
FROM ubuntu:24.04
RUN apt-get update -q \
 && apt-get install -qy --no-install-recommends nftables procps socat \
 && rm -rf /var/lib/apt/lists/*
COPY --from=gost /bin/gost /usr/local/bin/gost
COPY limit.sh rules.nft egress.yaml /hud/
CMD ["sleep", "infinity"]
