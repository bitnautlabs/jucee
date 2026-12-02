# Jelly mascot assets

App icon: `AppIcon.png` (1024 px) and the bundled `AppIcon.icns`.
Menu bar: `../Sources/Jucee/Resources/jucee.png` (filled active) and
`../Sources/Jucee/Resources/jucee-outline.png` (outlined inactive).
Both are transparent 256 px template images; macOS supplies their display color.

The source is the approved jelly mascot: orange center, pink rim, small face,
two feet, dark plum tile, no internal connectors. `AppIcon-source.png` preserves
that source. The renderer
`../scripts/render-jelly-icons.swift` creates clean alpha and the menu symbols.
Run it from `launcher/`. Package the PNG at standard iconset sizes with `sips`
and `iconutil` to rebuild the ICNS. Existing app builds must be rebuilt to use
these resources; editing these files does not change a running installed app.
