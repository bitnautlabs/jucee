import AppKit
import CoreText

let width = 600
let height = 380

func registerFont(_ path: String) -> CTFont? {
    let url = URL(fileURLWithPath: path) as CFURL
    CTFontManagerRegisterFontsForURL(url, .process, nil)
    guard let descs = CTFontManagerCreateFontDescriptorsFromURL(url) as? [CTFontDescriptor] else {
        return nil
    }
    let chosen = descs.first {
        (CTFontDescriptorCopyAttribute($0, kCTFontNameAttribute) as? String) == "Fredoka-Bold"
    } ?? descs.last
    return chosen.map { CTFontCreateWithFontDescriptor($0, 30, nil) }
}

func makeImage(scale: Int, wordmarkFont: CTFont?) -> Data {
    let w = width * scale
    let h = height * scale
    let cs = CGColorSpaceCreateDeviceRGB()
    let ctx = CGContext(
        data: nil,
        width: w,
        height: h,
        bitsPerComponent: 8,
        bytesPerRow: w * 4,
        space: cs,
        bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
    )!

    ctx.scaleBy(x: CGFloat(scale), y: CGFloat(scale))

    let bgColors = [
        CGColor(red: 0.965, green: 0.953, blue: 0.945, alpha: 1.0),
        CGColor(red: 0.929, green: 0.914, blue: 0.902, alpha: 1.0),
    ] as CFArray
    let bgGrad = CGGradient(colorsSpace: cs, colors: bgColors, locations: [0.0, 1.0])!
    ctx.drawLinearGradient(
        bgGrad,
        start: CGPoint(x: 0, y: CGFloat(height)),
        end: CGPoint(x: 0, y: 0),
        options: []
    )

    let glowColors = [
        CGColor(red: 1.0, green: 0.45, blue: 0.22, alpha: 0.14),
        CGColor(red: 1.0, green: 0.28, blue: 0.42, alpha: 0.05),
        CGColor(red: 1.0, green: 0.28, blue: 0.42, alpha: 0.0),
    ] as CFArray
    let glowGrad = CGGradient(colorsSpace: cs, colors: glowColors, locations: [0.0, 0.55, 1.0])!
    ctx.drawRadialGradient(
        glowGrad,
        startCenter: CGPoint(x: 170, y: 190),
        startRadius: 0,
        endCenter: CGPoint(x: 170, y: 190),
        endRadius: 165,
        options: []
    )

    let dotColor = CGColor(red: 0.18, green: 0.12, blue: 0.15, alpha: 0.045)
    ctx.setFillColor(dotColor)
    stride(from: 24, to: width, by: 24).forEach { x in
        stride(from: 24, to: height, by: 24).forEach { y in
            ctx.fillEllipse(in: CGRect(x: CGFloat(x) - 0.75, y: CGFloat(y) - 0.75, width: 1.5, height: 1.5))
        }
    }

    let dropRect = CGRect(x: 364, y: 122, width: 132, height: 132)
    let dropPath = CGPath(roundedRect: dropRect, cornerWidth: 28, cornerHeight: 28, transform: nil)
    ctx.saveGState()
    ctx.setFillColor(CGColor(red: 1.0, green: 1.0, blue: 1.0, alpha: 0.48))
    ctx.addPath(dropPath)
    ctx.fillPath()
    ctx.setStrokeColor(CGColor(red: 0.18, green: 0.12, blue: 0.15, alpha: 0.14))
    ctx.setLineWidth(1.5)
    ctx.setLineDash(phase: 0, lengths: [6, 5])
    ctx.addPath(dropPath)
    ctx.strokePath()
    ctx.restoreGState()

    ctx.saveGState()
    ctx.setStrokeColor(CGColor(red: 0.94, green: 0.38, blue: 0.22, alpha: 0.88))
    ctx.setLineWidth(3.0)
    ctx.setLineCap(.round)
    ctx.setLineJoin(.round)
    let ay: CGFloat = 188
    ctx.move(to: CGPoint(x: 268, y: ay))
    ctx.addLine(to: CGPoint(x: 332, y: ay))
    ctx.move(to: CGPoint(x: 319, y: ay + 11))
    ctx.addLine(to: CGPoint(x: 333, y: ay))
    ctx.addLine(to: CGPoint(x: 319, y: ay - 11))
    ctx.strokePath()
    ctx.restoreGState()

    let brandFont: NSFont = (wordmarkFont as NSFont?) ?? NSFont.systemFont(ofSize: 28, weight: .bold)
    let titleAttr: [NSAttributedString.Key: Any] = [
        .font: brandFont,
        .foregroundColor: NSColor(red: 0.13, green: 0.08, blue: 0.11, alpha: 1.0),
    ]
    let dotAttr: [NSAttributedString.Key: Any] = [
        .font: brandFont,
        .foregroundColor: NSColor(red: 0.95, green: 0.38, blue: 0.20, alpha: 1.0),
    ]
    let wordmark = NSMutableAttributedString(string: "jucee", attributes: titleAttr)
    wordmark.append(NSAttributedString(string: ".", attributes: dotAttr))

    let subAttr: [NSAttributedString.Key: Any] = [
        .font: NSFont.systemFont(ofSize: 13, weight: .medium),
        .foregroundColor: NSColor(red: 0.34, green: 0.28, blue: 0.31, alpha: 0.85),
    ]
    let subtitle = NSAttributedString(string: "Drag Jucee to Applications to install", attributes: subAttr)

    let gfx = NSGraphicsContext(cgContext: ctx, flipped: false)
    NSGraphicsContext.saveGraphicsState()
    NSGraphicsContext.current = gfx
    let wmSize = wordmark.size()
    wordmark.draw(at: CGPoint(x: (CGFloat(width) - wmSize.width) / 2.0, y: CGFloat(height) - 64))
    let subSize = subtitle.size()
    subtitle.draw(at: CGPoint(x: (CGFloat(width) - subSize.width) / 2.0, y: 34))
    NSGraphicsContext.restoreGraphicsState()

    let rep = NSBitmapImageRep(cgImage: ctx.makeImage()!)
    rep.size = NSSize(width: width, height: height)
    return rep.representation(using: .png, properties: [:])!
}

let args = CommandLine.arguments
let out1x = args.count > 1 ? args[1] : "dmg-bg-1x.png"
let out2x = args.count > 2 ? args[2] : "dmg-bg-2x.png"
let fontPath = args.count > 3 ? args[3] : "../console/Fredoka.woff2"
let wordmarkFont = FileManager.default.fileExists(atPath: fontPath) ? registerFont(fontPath) : nil

try makeImage(scale: 1, wordmarkFont: wordmarkFont).write(to: URL(fileURLWithPath: out1x))
try makeImage(scale: 2, wordmarkFont: wordmarkFont).write(to: URL(fileURLWithPath: out2x))
