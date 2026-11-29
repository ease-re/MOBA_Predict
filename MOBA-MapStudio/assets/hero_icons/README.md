# Official Honor of Kings hero portrait assets

The project uses 133 local hero portraits from Tencent's public Honor of Kings hero catalog. Official catalog: https://pvp.qq.com/web201605/herolist.shtml. Portrait URL pattern: https://game.gtimg.cn/images/yxzj/img201606/heroimg/{hero_id}/{hero_id}.jpg. These official hero portraits are used for map rendering, not screenshots cut from a match minimap.

`minimap_templates/` contains recognition-only samples derived from the user's manually labeled six-frame match batch for 鲁班七号 (112), 夏洛特 (536), and 澜 (528). They improve detection of those confirmed in-game portraits; the renderer still uses the independent official portraits above. For other heroes, the detector falls back to a strict catalog-image match and leaves weak matches unconfirmed.

The public hero catalog does not expose standalone high-resolution minimap artwork for towers or large neutral monsters. The project currently draws those as original vector symbols; they are not presented as official game assets.

Copyright remains with Tencent and other rights holders. Included for local research and project demonstration; do not redistribute or use commercially without permission.
