# gateway 14 · 精确缓存验收卡

- 装置：mock 上游（seen 计数取证）+ --cache-exact --cache-ttl 5
- 时间：2026-11-03 02:19:20

- ✅ 第一次 miss（mock +1）、第二次 hit（mock +0）
- ✅ temp=0.7 → x-cache=miss
- ✅ 6s 后 miss，mock +1
- ✅ 上游实际调用 50/100（重复一半被缓存消除）
- ✅ x-cache=hit，SSE 拼出「mock ok…」，[DONE] 到

## 结论

✅ 断言 ①②③④⑤ 全部通过
