import AppKit

private func allButtons(in view: NSView?) -> [NSButton] {
    guard let view else { return [] }
    return view.subviews.flatMap { ($0 as? NSButton).map { [$0] } ?? allButtons(in: $0) }
}

private func clickButton(_ title: String, in window: NSWindow?) -> Bool {
    guard let button = allButtons(in: window?.contentView).first(where: { $0.title == title }) else {
        return false
    }
    button.performClick(nil)
    return true
}

private func spinUntil(timeout: TimeInterval = 2.0, _ predicate: () -> Bool) -> Bool {
    let deadline = Date().addingTimeInterval(timeout)
    while Date() < deadline {
        if predicate() { return true }
        RunLoop.main.run(until: Date().addingTimeInterval(0.01))
    }
    return predicate()
}

private final class TestWindowHost: NSObject, NSWindowDelegate {
    let window: NSWindow
    let closer = WindowBackgroundCloser()
    var confirmResult = true
    var confirmCalls = 0
    var sheetDetachedAtConfirm = false
    var sheetDetachedAtClose = false
    var didClose = false
    var sheetDidEndCount = 0

    override init() {
        window = NSWindow(
            contentRect: NSRect(x: 80, y: 80, width: 320, height: 220),
            styleMask: [.titled, .closable, .miniaturizable, .resizable],
            backing: .buffered,
            defer: false
        )
        super.init()
        window.isReleasedWhenClosed = false
        window.delegate = self
    }

    func confirmLeaving(shouldContinue: @escaping () -> Bool, _ then: @escaping (Bool) -> Void) {
        confirmCalls += 1
        sheetDetachedAtConfirm = (window.attachedSheet == nil && window.sheets.isEmpty)
        let allow = confirmResult
        DispatchQueue.main.async {
            guard shouldContinue() else { then(false); return }
            then(allow)
        }
    }

    func windowWillBeginSheet(_ notification: Notification) {
        guard let sender = notification.object as? NSWindow, sender === window else { return }
        closer.noteSheetWillBegin(for: sender)
    }

    func windowDidEndSheet(_ notification: Notification) {
        guard let sender = notification.object as? NSWindow, sender === window else { return }
        sheetDidEndCount += 1
        closer.noteSheetDidEnd(for: sender)
    }

    func windowShouldClose(_ sender: NSWindow) -> Bool {
        confirmLeaving(shouldContinue: { true }) { leave in
            if leave { sender.close() }
        }
        return false
    }

    func windowWillClose(_ notification: Notification) {
        if let sender = notification.object as? NSWindow, sender !== window { return }
        sheetDetachedAtClose = (window.attachedSheet == nil && window.sheets.isEmpty)
        didClose = true
        closer.reset()
        window.delegate = nil
    }
}

@main
struct BackgroundCloseCheck {
    static func main() {
        _ = NSApplication.shared
        NSApp.setActivationPolicy(.accessory)
        var failed = 0
        func require(_ ok: Bool, _ what: String) {
            print(ok ? "  ok    \(what)" : "  FAIL  \(what)")
            if !ok { failed += 1 }
        }

        do {
            let host = TestWindowHost()
            host.window.orderFront(nil)
            let alert = NSAlert()
            alert.messageText = "Keep Jucee running in the background?"
            alert.addButton(withTitle: "Keep Running in Background")
            alert.addButton(withTitle: "Quit Jucee")
            alert.addButton(withTitle: "Cancel")

            var handlerCalled = false
            var closingRightAfterRequest = false
            var confirmSawSheetEnded = false
            alert.beginSheetModal(for: host.window) { response in
                handlerCalled = true
                if response == .alertFirstButtonReturn {
                    host.closer.requestClose(window: host.window, afterAlertSheet: true) { shouldContinue, done in
                        confirmSawSheetEnded = (host.sheetDidEndCount >= 1)
                        host.confirmLeaving(shouldContinue: shouldContinue, done)
                    }
                    closingRightAfterRequest = host.closer.isClosing
                }
            }
            require(spinUntil { host.window.attachedSheet != nil },
                    "quit alert attaches as a sheet to the console window")
            require(clickButton("Keep Running in Background", in: alert.window),
                    "Keep Running in Background button can be clicked")
            require(spinUntil { handlerCalled }, "beginSheetModal completion handler runs")
            require(closingRightAfterRequest, "isClosing stays true while waiting for sheet dismissal")
            let closed = spinUntil(timeout: 2.0) { host.didClose && !host.window.isVisible }
            require(closed, "clicking Keep Running in Background on an attached sheet closes the console window")
            require(host.confirmCalls == 1 && confirmSawSheetEnded && host.sheetDetachedAtConfirm && host.sheetDetachedAtClose,
                    "background close waits for windowDidEndSheet before running confirmLeaving and closing")
            require(!host.closer.isClosing, "isClosing resets to false after close")
            host.window.close()
        }

        do {
            let host = TestWindowHost()
            host.window.orderFront(nil)
            let quitAlert = NSAlert()
            quitAlert.messageText = "Keep Jucee running in the background?"
            quitAlert.addButton(withTitle: "Keep Running in Background")
            quitAlert.addButton(withTitle: "Cancel")

            var leaveSheet: NSAlert?
            quitAlert.beginSheetModal(for: host.window) { response in
                if response == .alertFirstButtonReturn {
                    host.closer.requestClose(window: host.window, afterAlertSheet: true) { shouldContinue, done in
                        guard shouldContinue() else { done(false); return }
                        let dirty = NSAlert()
                        dirty.messageText = "Leave this page?"
                        dirty.addButton(withTitle: "Leave Page")
                        dirty.addButton(withTitle: "Stay")
                        leaveSheet = dirty
                        dirty.beginSheetModal(for: host.window) { r in
                            done(shouldContinue() && r == .alertFirstButtonReturn)
                        }
                    }
                }
            }
            _ = spinUntil { host.window.attachedSheet != nil }
            _ = clickButton("Keep Running in Background", in: quitAlert.window)
            let dirtyShown = spinUntil(timeout: 2.0) { leaveSheet != nil && host.window.attachedSheet === leaveSheet?.window }
            require(dirtyShown, "dirty page presents real Leave this page? sheet after quit sheet ends")
            _ = clickButton("Stay", in: leaveSheet?.window)
            _ = spinUntil { host.sheetDidEndCount >= 2 }
            RunLoop.main.run(until: Date().addingTimeInterval(0.1))
            require(!host.didClose && host.window.isVisible && !host.closer.isClosing,
                    "clicking Stay keeps the console window open and clears closing state")

            let other = NSAlert()
            other.messageText = "Other sheet"
            other.addButton(withTitle: "OK")
            other.beginSheetModal(for: host.window) { _ in }
            _ = spinUntil { host.window.attachedSheet != nil }
            _ = clickButton("OK", in: other.window)
            _ = spinUntil { host.sheetDidEndCount >= 3 }
            RunLoop.main.run(until: Date().addingTimeInterval(0.1))
            require(!host.didClose && host.window.isVisible,
                    "dismissing a later sheet does not replay a cancelled background close")

            let retry = NSAlert()
            retry.messageText = "Keep Jucee running in the background?"
            retry.addButton(withTitle: "Keep Running in Background")
            var retryDirty: NSAlert?
            retry.beginSheetModal(for: host.window) { _ in
                host.closer.requestClose(window: host.window, afterAlertSheet: true) { shouldContinue, done in
                    guard shouldContinue() else { done(false); return }
                    let dirty = NSAlert()
                    dirty.messageText = "Leave this page?"
                    dirty.addButton(withTitle: "Leave Page")
                    dirty.addButton(withTitle: "Stay")
                    retryDirty = dirty
                    dirty.beginSheetModal(for: host.window) { r in
                        done(shouldContinue() && r == .alertFirstButtonReturn)
                    }
                }
            }
            _ = spinUntil { host.window.attachedSheet != nil }
            _ = clickButton("Keep Running in Background", in: retry.window)
            _ = spinUntil(timeout: 2.0) { retryDirty != nil && host.window.attachedSheet === retryDirty?.window }
            _ = clickButton("Leave Page", in: retryDirty?.window)
            require(spinUntil(timeout: 2.0) { host.didClose && !host.window.isVisible },
                    "clicking Leave Page on the dirty confirmation closes the window")
            host.window.close()
        }

        do {
            let host = TestWindowHost()
            host.window.orderFront(nil)
            let alert = NSAlert()
            alert.messageText = "Keep Jucee running in the background?"
            alert.addButton(withTitle: "Keep Running in Background")

            var handlerReturned = false
            alert.beginSheetModal(for: host.window) { _ in
                host.closer.requestClose(window: host.window, afterAlertSheet: true) { shouldContinue, done in
                    host.confirmLeaving(shouldContinue: shouldContinue, done)
                }
                handlerReturned = true
            }
            _ = spinUntil { host.window.attachedSheet != nil }
            _ = clickButton("Keep Running in Background", in: alert.window)
            if !handlerReturned { _ = spinUntil { handlerReturned } }
            let wasClosing = host.closer.isClosing
            host.closer.cancelPendingClose()
            _ = spinUntil { host.sheetDidEndCount >= 1 }
            RunLoop.main.run(until: Date().addingTimeInterval(0.15))
            require(wasClosing && !host.didClose && host.window.isVisible && host.confirmCalls == 0 && !host.closer.isClosing,
                    "reopening the console while closing cancels the pending background close before confirmLeaving runs")
            host.window.close()
        }

        do {
            let host = TestWindowHost()
            host.window.orderFront(nil)
            var shouldContinueAfterCancel = true
            host.closer.requestClose(window: host.window, afterAlertSheet: false) { shouldContinue, done in
                host.closer.cancelPendingClose()
                shouldContinueAfterCancel = shouldContinue()
                done(true)
            }
            RunLoop.main.run(until: Date().addingTimeInterval(0.1))
            require(!shouldContinueAfterCancel && !host.didClose && host.window.isVisible && !host.closer.isClosing,
                    "cancelling while confirmLeaving is in flight invalidates shouldContinue and blocks close")
            host.window.close()
        }

        do {
            let host = TestWindowHost()
            host.window.orderFront(nil)
            let alert = NSAlert()
            alert.messageText = "Already ended sheet"
            alert.addButton(withTitle: "OK")
            alert.beginSheetModal(for: host.window) { _ in }
            _ = spinUntil { host.window.attachedSheet != nil }
            _ = clickButton("OK", in: alert.window)
            _ = spinUntil { host.sheetDidEndCount >= 1 && host.window.attachedSheet == nil }

            host.closer.requestClose(window: host.window, afterAlertSheet: true) { shouldContinue, done in
                host.confirmLeaving(shouldContinue: shouldContinue, done)
            }
            require(spinUntil(timeout: 1.5) { host.didClose && !host.window.isVisible },
                    "requestClose with afterAlertSheet=true still closes if windowDidEndSheet already fired")
            host.window.close()
        }

        do {
            let host = TestWindowHost()
            host.window.orderOut(nil)
            host.closer.requestClose(window: host.window, afterAlertSheet: false) { shouldContinue, done in
                host.confirmLeaving(shouldContinue: shouldContinue, done)
            }
            require(spinUntil(timeout: 1.0) { host.didClose },
                    "closing an ordered-out open console window (hidden app) still triggers close")
            host.window.close()
        }

        do {
            let host = TestWindowHost()
            host.window.orderFront(nil)
            var firstResp: NSApplication.ModalResponse?
            var secondResp: NSApplication.ModalResponse?
            let s1 = NSAlert()
            s1.messageText = "First existing sheet"
            s1.addButton(withTitle: "OK")
            let s2 = NSAlert()
            s2.messageText = "Second queued sheet"
            s2.addButton(withTitle: "OK")
            s1.beginSheetModal(for: host.window) { firstResp = $0 }
            s2.beginSheetModal(for: host.window) { secondResp = $0 }
            _ = spinUntil { host.window.attachedSheet === s1.window && host.window.sheets.count == 2 }

            host.closer.requestClose(window: host.window, afterAlertSheet: false) { shouldContinue, done in
                host.confirmLeaving(shouldContinue: shouldContinue, done)
            }
            let closed = spinUntil(timeout: 3.0) { host.didClose && !host.window.isVisible }
            require(closed && firstResp == .cancel && secondResp == .cancel && host.sheetDetachedAtConfirm && host.sheetDidEndCount >= 1,
                    "closing from a modal alert dismisses both an attached sheet and a queued sheet before closing")
            host.window.close()
        }

        print(failed == 0 ? "background close: ok" : "background close: \(failed) failed")
        exit(failed == 0 ? 0 : 1)
    }
}
