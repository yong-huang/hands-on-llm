# gateway 04 · 虚拟 API Key 验收卡（认证 / 授权 / 轮换 / 哈希落库）

- 网关：http://127.0.0.1:8000（minigw 0.3.0，--registry + --keys-db）
- 时间：2026-11-03 02:16:56
- key：admin(*) · mini-only(qwen-mini) · expired(已过期) · 轮换一次 · 禁用一次

- ✅ 无 key → 401 missing
- ✅ 乱 key → 401 invalid
- ✅ 合法 key + 白名单内模型 → 200
- ✅ 白名单外模型 → 403 model_forbidden
- ✅ 过期 key → 401 key_expired
- ✅ 旧 key 5 连发 → [401, 401, 401, 401, 401]
- ✅ 新 key → 200（白名单继承）
- ✅ 5 把明文 key 均不在 dump 中（泄漏 0）
- ✅ * 白名单两模型 → 200/200
- ✅ 禁用后 → 401 key_disabled

## 结论

✅ 断言 ①②③ 全部通过（含附加 ④）
