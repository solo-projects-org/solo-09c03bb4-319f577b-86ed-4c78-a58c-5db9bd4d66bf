# 零依赖 Node 静态服务：仅需 Node 运行时，无需 npm install
FROM node:22-alpine

WORKDIR /app

# 拷贝应用源码（引擎、静态页、静态服务器、测试）
COPY public ./public
COPY js ./js
COPY test ./test
COPY server.js package.json ./

ENV NODE_ENV=production
ENV PORT=8080
EXPOSE 8080

# 健康检查：命中首页即视为就绪
HEALTHCHECK --interval=30s --timeout=3s --start-period=5s --retries=3 \
  CMD node -e "fetch('http://localhost:'+(process.env.PORT||8080)+'/').then(r=>process.exit(r.ok?0:1)).catch(()=>process.exit(1))"

CMD ["node", "server.js"]
