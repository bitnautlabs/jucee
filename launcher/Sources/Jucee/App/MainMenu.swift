import AppKit

enum MainMenu {
    static func make(quitTarget: AnyObject? = nil) -> NSMenu {
        let bar = NSMenu()

        let app = NSMenu(title: "Jucee")
        app.addItem(withTitle: "About Jucee",
                    action: #selector(NSApplication.orderFrontStandardAboutPanel(_:)), keyEquivalent: "")
        app.addItem(.separator())
        app.addItem(withTitle: "Hide Jucee", action: #selector(NSApplication.hide(_:)), keyEquivalent: "h")
        let others = app.addItem(withTitle: "Hide Others",
                                 action: #selector(NSApplication.hideOtherApplications(_:)),
                                 keyEquivalent: "h")
        others.keyEquivalentModifierMask = [.command, .option]
        app.addItem(withTitle: "Show All",
                    action: #selector(NSApplication.unhideAllApplications(_:)), keyEquivalent: "")
        app.addItem(.separator())
        let quitItem = app.addItem(withTitle: "Quit Jucee",
                                   action: quitTarget != nil ? #selector(AppDelegate.quitFromMainMenu(_:)) : #selector(NSApplication.terminate(_:)),
                                   keyEquivalent: "q")
        quitItem.target = quitTarget
        add(app, to: bar)

        let file = NSMenu(title: "File")
        file.addItem(withTitle: "Close Window", action: #selector(NSWindow.performClose(_:)),
                     keyEquivalent: "w")
        add(file, to: bar)

        let edit = NSMenu(title: "Edit")
        edit.addItem(withTitle: "Undo", action: Selector(("undo:")), keyEquivalent: "z")
        let redo = edit.addItem(withTitle: "Redo", action: Selector(("redo:")), keyEquivalent: "z")
        redo.keyEquivalentModifierMask = [.command, .shift]
        edit.addItem(.separator())
        edit.addItem(withTitle: "Cut", action: #selector(NSText.cut(_:)), keyEquivalent: "x")
        edit.addItem(withTitle: "Copy", action: #selector(NSText.copy(_:)), keyEquivalent: "c")
        edit.addItem(withTitle: "Paste", action: #selector(NSText.paste(_:)), keyEquivalent: "v")
        edit.addItem(withTitle: "Select All", action: #selector(NSText.selectAll(_:)), keyEquivalent: "a")
        add(edit, to: bar)

        let view = NSMenu(title: "View")
        view.addItem(withTitle: "Reload Page", action: #selector(ConsoleWindow.reloadPage(_:)),
                     keyEquivalent: "r")
        view.addItem(.separator())
        view.addItem(withTitle: "Actual Size", action: #selector(ConsoleWindow.actualSizePage(_:)),
                     keyEquivalent: "0")
        view.addItem(withTitle: "Zoom In", action: #selector(ConsoleWindow.zoomInPage(_:)),
                     keyEquivalent: "+")
        let zoomInTwin = view.addItem(withTitle: "Zoom In",
                                      action: #selector(ConsoleWindow.zoomInPage(_:)),
                                      keyEquivalent: "=")
        zoomInTwin.isHidden = true
        zoomInTwin.allowsKeyEquivalentWhenHidden = true
        view.addItem(withTitle: "Zoom Out", action: #selector(ConsoleWindow.zoomOutPage(_:)),
                     keyEquivalent: "-")
        view.addItem(.separator())
        view.addItem(withTitle: "Back", action: #selector(ConsoleWindow.goBackPage(_:)),
                     keyEquivalent: "[")
        view.addItem(withTitle: "Forward", action: #selector(ConsoleWindow.goForwardPage(_:)),
                     keyEquivalent: "]")
        add(view, to: bar)

        let window = NSMenu(title: "Window")
        window.addItem(withTitle: "Minimize", action: #selector(NSWindow.performMiniaturize(_:)),
                       keyEquivalent: "m")
        window.addItem(withTitle: "Zoom", action: #selector(NSWindow.performZoom(_:)), keyEquivalent: "")
        window.addItem(.separator())
        window.addItem(withTitle: "Bring All to Front",
                       action: #selector(NSApplication.arrangeInFront(_:)), keyEquivalent: "")
        add(window, to: bar)
        NSApp.windowsMenu = window

        return bar
    }

    private static func add(_ menu: NSMenu, to bar: NSMenu) {
        let item = NSMenuItem(title: menu.title, action: nil, keyEquivalent: "")
        item.submenu = menu
        bar.addItem(item)
    }
}
