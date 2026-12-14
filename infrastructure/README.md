# Infrastructure Directory

This directory contains deployment and reverse-proxy configurations for the **Agentic AI-Based Skin Lesion Analysis and Risk Awareness System**.

## Contents

- `nginx/default.conf.template`: Baseline Nginx reverse proxy configuration that routes `/api/` requests to the Express backend and `/` requests to the frontend, while keeping the Python `agent-service` and `mongodb` isolated on the internal Docker network.

## Security Notes

- The `agent-service` and `mongodb` containers should never be exposed directly to public traffic.
- In production, terminate TLS/HTTPS at Nginx (or a cloud load balancer) and configure strict HTTPS redirects and HSTS headers.
