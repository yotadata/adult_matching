FROM mcr.microsoft.com/playwright:v1.49.1-noble
WORKDIR /test
RUN npm init -y >/dev/null && npm install --no-audit --no-fund playwright@1.49.1
COPY *.mjs targets.txt ./
CMD ["node", "render.mjs"]
