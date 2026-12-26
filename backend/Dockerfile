FROM node:22-alpine

WORKDIR /app

# Create non-root user and writable storage directory for least-privilege runtime execution
RUN addgroup -S appgroup && adduser -S appuser -G appgroup \
    && mkdir -p /app/storage && chown -R appuser:appgroup /app/storage

COPY package*.json ./
RUN npm ci --omit=dev && npm cache clean --force

COPY --chown=appuser:appgroup . .

USER appuser

EXPOSE 5000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD node -e "fetch('http://127.0.0.1:' + (process.env.PORT || 5000) + '/api/health').then((r) => process.exit(r.ok ? 0 : 1)).catch(() => process.exit(1))"

CMD ["node", "server.js"]
