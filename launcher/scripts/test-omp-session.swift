import Foundation

@main
struct OmpSessionCheck {
    static func main() {
        var failed = 0
        func require(_ ok: Bool, _ what: String) {
            print(ok ? "  ok    \(what)" : "  FAIL  \(what)")
            if !ok { failed += 1 }
        }
        func models(_ json: String) -> Data { Data(json.utf8) }

        let runningBool = models(#"{"object":"list","data":[{"id":"Idle Model","running":false},{"id":"Mistral-5-Nano-95B","running":true}]}"#)
        require(OmpLaunchPolicy.runningModelID(fromModelsData: runningBool) == "Mistral-5-Nano-95B",
                "a /v1/models row with running:true yields its clean id")
        require(OmpLaunchPolicy.sessionArguments(fromModelsData: runningBool)
                    == ["--model", "jucee/Mistral-5-Nano-95B"],
                "running:true produces the jucee provider model argument")

        let runningBoolFalseOverride = models(#"{"object":"list","data":[{"id":"Old Label (running)","running":false}]}"#)
        require(OmpLaunchPolicy.sessionArguments(fromModelsData: runningBoolFalseOverride).isEmpty,
                "explicit running:false is respected over a legacy suffix")

        let running = models(#"{"object":"list","data":[{"id":"Huggingface Q4_K_M (running)"},{"id":"GLM-5.3-Flash · GLM-5.3-Flash-Q4_K"}]}"#)
        require(OmpLaunchPolicy.runningModelID(fromModelsData: running) == "Huggingface Q4_K_M",
                "a running /v1/models row yields its unmarked OMP model id")
        require(OmpLaunchPolicy.sessionArguments(fromModelsData: running)
                    == ["--model", "jucee/Huggingface Q4_K_M"],
                "the app launch carries the running model's jucee provider id")

        let twin = models(#"{"object":"list","data":[{"id":"GLM-5.3-Flash · GLM-5.3-Flash-Q4_K (running)"}]}"#)
        require(OmpLaunchPolicy.sessionArguments(fromModelsData: twin)
                    == ["--model", "jucee/GLM-5.3-Flash · GLM-5.3-Flash-Q4_K"],
                "disambiguated twin labels preserve their full id")

        let slash = models(#"{"object":"list","data":[{"id":"Amazon Ergo IQ2_XXS / Q2_K (running)"}]}"#)
        require(OmpLaunchPolicy.sessionArguments(fromModelsData: slash)
                    == ["--model", "jucee/Amazon Ergo IQ2_XXS / Q2_K"],
                "model labels containing slashes are preserved")

        let blend = models(#"{"object":"list","data":[{"id":"fast-pipe (blend, running)"}]}"#)
        require(OmpLaunchPolicy.runningModelID(fromModelsData: blend) == "fast-pipe (blend)",
                "a running blend row unmarks ', running)' to ')' like jucee-models.ts")
        require(OmpLaunchPolicy.sessionArguments(fromModelsData: blend)
                    == ["--model", "jucee/fast-pipe (blend)"],
                "a running blend row produces its jucee provider model argument")

        let secondRunning = models(#"{"object":"list","data":[{"id":"Idle Model"},{"id":"  Qwen3.8-Flash-Next Q4 (running)  "}]}"#)
        require(OmpLaunchPolicy.runningModelID(fromModelsData: secondRunning) == "Qwen3.8-Flash-Next Q4",
                "whitespace is trimmed and non-running rows are skipped")

        let noneRunning = models(#"{"object":"list","data":[{"id":"Huggingface Q4_K_M"},{"id":"Hy4 Flash Q8_0"}]}"#)
        require(OmpLaunchPolicy.sessionArguments(fromModelsData: noneRunning).isEmpty,
                "a list with no running marker leaves the session default alone")

        let emptyList = models(#"{"object":"list","data":[]}"#)
        require(OmpLaunchPolicy.sessionArguments(fromModelsData: emptyList).isEmpty,
                "an empty /v1/models list leaves the session default alone")

        let bareMarker = models(#"{"object":"list","data":[{"id":" (running)"},{"id":", running)"},{"id":"(, running)"},{"id":"foo (, running)"}]}"#)
        require(OmpLaunchPolicy.sessionArguments(fromModelsData: bareMarker).isEmpty,
                "bare or malformed running markers do not produce an invalid argument")

        let malformed = models("not json")
        require(OmpLaunchPolicy.sessionArguments(fromModelsData: malformed).isEmpty,
                "malformed /v1/models data leaves the session default alone")

        require(OmpLaunchPolicy.sessionArguments(fromModelsData: nil).isEmpty,
                "an unreadable /v1/models response leaves the session default alone")

        print(failed == 0 ? "omp-session: ok" : "omp-session: \(failed) failed")
        exit(failed == 0 ? 0 : 1)
    }
}
