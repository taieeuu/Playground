# Cloudflare WARP Multi-Instance Proxy

A Docker Compose setup that runs multiple Cloudflare WARP instances as SOCKS5 proxies, with a FastAPI application and Nginx load balancer on top.

## Architecture

```
Client
  └── Nginx (port 80, round-robin)
        ├── app_1 (FastAPI) ── warp_1 (SOCKS5 :1080)
        └── app_2 (FastAPI) ── warp_2 (SOCKS5 :1080)
```

- **warp_1 / warp_2** — Cloudflare WARP containers exposing a SOCKS5 proxy
- **app_1 / app_2** — FastAPI services that route outbound traffic through their respective WARP instance
- **nginx** — Round-robin load balancer across the two app instances

## Prerequisites

- Docker & Docker Compose
- Linux host (requires `/dev/net/tun` and `NET_ADMIN` capability)

## Quick Start

```bash
docker compose up -d
```

Nginx listens on port 80. Test the endpoint:

```bash
curl http://localhost/ip
```

Each request is load-balanced to one of the app instances and returns the public IP seen through that WARP tunnel:

```json
{ "ip": "104.x.x.x", "instance": "app_1" }
```

Run multiple times to verify different instances (and potentially different IPs) respond:

```bash
for i in $(seq 1 6); do curl -s http://localhost/ip; echo; done
```

## API

| Method | Path | Description |
|--------|------|-------------|
| GET | `/ip` | Returns the egress IP seen through WARP and the responding instance ID |

## Configuration

| Variable | Default | Description |
|----------|---------|-------------|
| `WARP_SLEEP` | `5` | Seconds to wait for WARP to connect on startup |
| `INSTANCE_ID` | `unknown` | Label returned in the `/ip` response to identify which app replied |

## Scaling

To add more WARP + app pairs, duplicate a `warp_N` / `app_N` block in `docker-compose.yml` and add the new `app_N` upstream to `nginx/nginx.conf`.

## Notes

- Each WARP container connects independently, so egress IPs may differ between instances.
- The WARP containers require `NET_ADMIN` capability and the `tun` device; this will not run on most managed container platforms without elevated privileges.
