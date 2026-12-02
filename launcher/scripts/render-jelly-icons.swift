import AppKit

func bitmap(_ size: Int, _ draw: (CGContext) -> Void) -> Data {
    let ctx = CGContext(data: nil, width: size, height: size, bitsPerComponent: 8,
        bytesPerRow: size * 4, space: CGColorSpaceCreateDeviceRGB(),
        bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
    ctx.translateBy(x: 0, y: CGFloat(size)); ctx.scaleBy(x: CGFloat(size)/100, y: -CGFloat(size)/100)
    draw(ctx)
    return NSBitmapImageRep(cgImage: ctx.makeImage()!).representation(using: .png, properties: [:])!
}
func body() -> CGPath {
    let p = CGMutablePath()
    p.move(to: CGPoint(x: 18, y: 76))
    p.addCurve(to: CGPoint(x: 40,y: 17), control1: CGPoint(x: 1,y: 71), control2: CGPoint(x: 14,y: 31))
    p.addCurve(to: CGPoint(x: 67,y: 20), control1: CGPoint(x: 53,y: 9), control2: CGPoint(x: 58,y: 10))
    p.addCurve(to: CGPoint(x: 84,y: 76), control1: CGPoint(x: 91,y: 34), control2: CGPoint(x: 103,y: 68))
    p.addCurve(to: CGPoint(x: 68,y: 85), control1: CGPoint(x: 91,y: 91), control2: CGPoint(x: 71,y: 94))
    p.addLine(to: CGPoint(x: 65,y: 81)); p.addLine(to: CGPoint(x: 35,y: 81))
    p.addCurve(to: CGPoint(x: 18,y: 76), control1: CGPoint(x: 28,y: 98), control2: CGPoint(x: 12,y: 89))
    p.closeSubpath(); return p
}
for outline in [false, true] {
    let data = bitmap(256) { c in
        c.setFillColor(NSColor.black.cgColor); c.setStrokeColor(NSColor.black.cgColor)
        c.setLineWidth(3.8); c.setLineJoin(.round); c.setLineCap(.round)
        c.addPath(body()); if outline { c.strokePath() } else { c.fillPath() }
        if !outline { c.setBlendMode(.clear) }
        for x in [36.0, 65.0] { c.fillEllipse(in: CGRect(x:x-3.2,y:43,width:6.4,height:6.4)) }
        c.move(to: CGPoint(x:46,y:53)); c.addQuadCurve(to: CGPoint(x:56,y:53), control: CGPoint(x:51,y:59)); c.strokePath()
    }
    try data.write(to: URL(fileURLWithPath: "Sources/Jucee/Resources/jucee\(outline ? "-outline" : "").png"))
}
let source = NSImage(contentsOfFile: "Resources/AppIcon-source.png")!
var proposed = CGRect(origin:.zero,size:source.size)
let original = source.cgImage(forProposedRect:&proposed,context:nil,hints:nil)!
let tile = original.cropping(to:CGRect(x:85,y:90,width:1085,height:1075))!
let data = bitmap(1024) { c in
    let rect = CGRect(x:5,y:5,width:90,height:90)
    c.addPath(CGPath(roundedRect:rect,cornerWidth:22,cornerHeight:22,transform:nil)); c.clip()
    c.translateBy(x:0,y:100); c.scaleBy(x:1,y:-1)
    c.draw(tile,in:rect)
}
try data.write(to:URL(fileURLWithPath:"Resources/AppIcon.png"))
