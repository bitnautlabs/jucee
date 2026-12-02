import Foundation

enum Watch {
    static func every(_ seconds: TimeInterval,
                      _ block: @escaping (Timer) -> Void) -> Timer {
        let timer = Timer(timeInterval: seconds, repeats: true, block: block)
        RunLoop.main.add(timer, forMode: .common)
        return timer
    }
}
