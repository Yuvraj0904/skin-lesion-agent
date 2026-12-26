FROM node:22-alpine

WORKDIR /app

RUN addgroup -S appgroup && adduser -S appuser -G appgroup \
    && chown appuser:appgroup /app

COPY --chown=appuser:appgroup package*.json ./
USER appuser
RUN npm ci --cache /tmp/.npm && npm cache clean --force --cache /tmp/.npm \
    && rm -rf /tmp/.npm \
    && mkdir -p /app/node_modules/.vite

COPY --chown=appuser:appgroup . .

EXPOSE 5173

CMD ["npm", "run", "dev"]
