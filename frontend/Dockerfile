FROM node:22-alpine

WORKDIR /app

RUN addgroup -S appgroup && adduser -S appuser -G appgroup

COPY package*.json ./
RUN npm ci && npm cache clean --force

COPY --chown=appuser:appgroup . .

USER appuser

EXPOSE 5173

CMD ["npm", "run", "dev"]
