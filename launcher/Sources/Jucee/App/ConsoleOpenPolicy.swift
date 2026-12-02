import Foundation

enum ConsoleOpenPolicy {
    static func acceptsConsoleLine(existing: URL?) -> Bool {
        existing == nil
    }

    static func destination(for url: URL) -> ConsoleDestination {
        switch url.scheme?.lowercased() {
        case "http": return url.port != nil ? .window : .browser
        case "about", "blob": return .window
        default: return .browser
        }
    }

    static func loopbackRewrite(for url: URL, ownPort: Int, ownHosts: Set<String>) -> URL? {
        guard url.scheme?.lowercased() == "http",
              url.port == ownPort,
              let host = url.host?.lowercased(),
              host != "127.0.0.1", host != "localhost", host != "::1",
              ownHosts.contains(host),
              var parts = URLComponents(url: url, resolvingAgainstBaseURL: false) else {
            return nil
        }
        parts.host = "127.0.0.1"
        if let items = parts.queryItems {
            let kept = items.filter { $0.name != "login" }
            parts.queryItems = kept.isEmpty ? nil : kept
        }
        return parts.url
    }
}

enum ConsoleDestination: Equatable {
    case window
    case browser
}
