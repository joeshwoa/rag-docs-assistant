# Deploying on a Linux server (Ubuntu)

1. Install Docker Engine and the Compose plugin.
2. Clone the repository to `/opt/rag-docs-assistant` and create `.env` from `.env.example` (real keys and passwords).
3. Start it: `docker compose up -d --build`. Migrations run automatically when the API container starts.
4. Start on boot: install `rag-docs-assistant.service` (see the comment at the top of the file).
5. HTTPS: put the server behind a TLS terminator (Cloudflare, Caddy, or certbot on the host nginx) that forwards to port `HTTP_PORT` (default 8080).
6. Only nginx is published on all interfaces. Grafana (3000), Prometheus (9090), Flower (5555), RabbitMQ UI (15672) and
   Postgres (5432) are bound to 127.0.0.1; reach them with an SSH tunnel, e.g. `ssh -L 3000:localhost:3000 user@server`.
7. Optional CI/CD: add the secrets listed in `.github/workflows/deploy.yml` and run the **Deploy** workflow from GitHub.

WhatsApp: in the Meta developer console set the webhook URL to `https://YOUR_DOMAIN/api/v1/webhooks/whatsapp`, the verify
token to `WHATSAPP_VERIFY_TOKEN`, subscribe to `messages`, and fill the other `WHATSAPP_*` values in `.env`.
