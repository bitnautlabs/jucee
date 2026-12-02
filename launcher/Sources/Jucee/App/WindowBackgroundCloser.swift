import AppKit

final class WindowBackgroundCloser {
    private weak var trackedWindow: NSWindow?
    private var sheetTransitionCount = 0
    private var pendingClose = false
    private var closingInFlight = false
    private var generation: UInt64 = 0
    private weak var pendingWindow: NSWindow?
    private var pendingConfirm: ((@escaping () -> Bool, @escaping (Bool) -> Void) -> Void)?

    var isClosing: Bool {
        pendingClose || closingInFlight
    }

    func noteSheetWillBegin(for window: NSWindow) {
        if trackedWindow !== window {
            trackedWindow = window
            sheetTransitionCount = 0
        }
        sheetTransitionCount += 1
        if pendingClose, pendingWindow === window {
            let token = generation
            DispatchQueue.main.async { [weak self, weak window] in
                guard let self, let window,
                      self.pendingClose, self.pendingWindow === window, self.generation == token,
                      let sheet = window.attachedSheet ?? window.sheets.first else { return }
                window.endSheet(sheet, returnCode: .cancel)
            }
        }
    }

    func noteSheetDidEnd(for window: NSWindow) {
        guard trackedWindow === window || pendingWindow === window else { return }
        if window.attachedSheet == nil && window.sheets.isEmpty {
            sheetTransitionCount = 0
        } else {
            sheetTransitionCount = max(0, sheetTransitionCount - 1)
        }
        guard pendingClose, pendingWindow === window else { return }
        let token = generation
        if let nextSheet = window.attachedSheet ?? window.sheets.first {
            window.endSheet(nextSheet, returnCode: .cancel)
            if window.attachedSheet != nil || !window.sheets.isEmpty {
                return
            }
            sheetTransitionCount = 0
        }
        guard pendingClose,
              pendingWindow === window,
              generation == token,
              sheetTransitionCount == 0,
              window.attachedSheet == nil,
              window.sheets.isEmpty,
              let confirm = pendingConfirm else { return }
        clearPending()
        scheduleClose(window: window, token: token, confirmLeaving: confirm)
    }

    func cancelPendingClose() {
        generation &+= 1
        closingInFlight = false
        clearPending()
    }

    func reset() {
        trackedWindow = nil
        sheetTransitionCount = 0
        cancelPendingClose()
    }

    func requestClose(
        window: NSWindow,
        afterAlertSheet: Bool,
        confirmLeaving: @escaping (@escaping () -> Bool, @escaping (Bool) -> Void) -> Void
    ) {
        if trackedWindow !== window {
            trackedWindow = window
            sheetTransitionCount = 0
        }
        generation &+= 1
        let token = generation
        closingInFlight = false
        let sheetActive = window.attachedSheet != nil || !window.sheets.isEmpty
            || (afterAlertSheet && sheetTransitionCount > 0)
        if sheetActive {
            pendingClose = true
            pendingWindow = window
            pendingConfirm = confirmLeaving
            if !afterAlertSheet, let sheet = window.attachedSheet ?? window.sheets.first {
                window.endSheet(sheet, returnCode: .cancel)
                if pendingClose,
                   pendingWindow === window,
                   generation == token,
                   window.attachedSheet == nil,
                   window.sheets.isEmpty,
                   sheetTransitionCount == 0 {
                    clearPending()
                    scheduleClose(window: window, token: token, confirmLeaving: confirmLeaving)
                }
            }
            return
        }
        clearPending()
        scheduleClose(window: window, token: token, confirmLeaving: confirmLeaving)
    }

    private func clearPending() {
        pendingClose = false
        pendingWindow = nil
        pendingConfirm = nil
    }

    private func scheduleClose(
        window: NSWindow,
        token: UInt64,
        confirmLeaving: @escaping (@escaping () -> Bool, @escaping (Bool) -> Void) -> Void
    ) {
        guard generation == token else { return }
        closingInFlight = true
        DispatchQueue.main.async { [weak self, weak window] in
            guard let self else { return }
            guard self.generation == token, let window else {
                if self.generation == token { self.closingInFlight = false }
                return
            }
            let stillPending: () -> Bool = { [weak self] in
                guard let self else { return false }
                return self.generation == token
            }
            confirmLeaving(stillPending) { [weak self, weak window] leave in
                guard let self else { return }
                guard self.generation == token else { return }
                self.closingInFlight = false
                guard leave, let window else { return }
                window.close()
            }
        }
    }
}
