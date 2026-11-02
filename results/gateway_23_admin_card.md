# gateway 23 · Admin API 与热更新验收卡

- 装置：mock + --admin-token + --templates-yaml + --registry（双配置热加载）
- 时间：2026-11-03 00:42:32

- ✅ 新 key 首请求 200（14ms < 1000ms）
- ✅ 无 admin token → 401
- ✅ 新模型 hot-new-model → 200（不重启进程）
- ✅ 1457 请求 → 连接错误 0、5xx 0
- ✅ reload → 400 reload_failed，旧配置照常服务（200）

## 结论

✅ 断言 ①②③④ 全部通过
