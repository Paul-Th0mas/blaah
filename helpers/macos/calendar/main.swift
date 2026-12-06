// calendar — print the calendar events between two times as JSON, via EventKit.
//
//   calendar <from-epoch-seconds> <to-epoch-seconds>
//
// Output (stdout): [{"title","start","end","url","location","notes","attendees":[{"name","email","me","status"}]}]

import EventKit
import Foundation

func fail(_ message: String) -> Never {
    fputs("error: \(message)\n", stderr)
    exit(1)
}

let args = CommandLine.arguments
guard args.count == 3, let from = Double(args[1]), let to = Double(args[2]) else {
    fail("usage: calendar <from-epoch> <to-epoch>")
}

let store = EKEventStore()

func granted() -> Bool {
    let status = EKEventStore.authorizationStatus(for: .event)
    if #available(macOS 14.0, *) {
        if status == .fullAccess { return true }
    } else if status == .authorized {
        return true
    }
    if status != .notDetermined { return false }
    let done = DispatchSemaphore(value: 0)
    var ok = false
    let handler: (Bool, Error?) -> Void = { g, _ in ok = g; done.signal() }
    if #available(macOS 14.0, *) {
        store.requestFullAccessToEvents(completion: handler)
    } else {
        store.requestAccess(to: .event, completion: handler)
    }
    done.wait()
    return ok
}

guard granted() else {
    fail("no calendar access — allow it in System Settings › Privacy & Security › Calendars")
}

func status(_ s: EKParticipantStatus) -> String {
    switch s {
    case .accepted: return "accepted"
    case .declined: return "declined"
    case .tentative: return "tentative"
    case .pending: return "pending"
    default: return "unknown"
    }
}

func email(_ p: EKParticipant) -> String {
    let url = p.url.absoluteString
    return url.lowercased().hasPrefix("mailto:") ? String(url.dropFirst(7)) : ""
}

let predicate = store.predicateForEvents(
    withStart: Date(timeIntervalSince1970: from), end: Date(timeIntervalSince1970: to), calendars: nil)
var out: [[String: Any]] = []
for e in store.events(matching: predicate) where !e.isAllDay {
    var people: [[String: Any]] = (e.attendees ?? []).map { p in
        ["name": p.name ?? "", "email": email(p), "me": p.isCurrentUser, "status": status(p.participantStatus)]
    }
    if let o = e.organizer, !people.contains(where: { ($0["email"] as? String)?.lowercased() == email(o).lowercased() && !email(o).isEmpty }) {
        people.append(["name": o.name ?? "", "email": email(o), "me": o.isCurrentUser, "status": "accepted"])
    }
    out.append([
        "title": e.title ?? "",
        "start": e.startDate.timeIntervalSince1970,
        "end": e.endDate.timeIntervalSince1970,
        "url": e.url?.absoluteString ?? "",
        "location": e.location ?? "",
        "notes": String((e.notes ?? "").prefix(2000)),
        "attendees": people,
    ])
}
let data = try! JSONSerialization.data(withJSONObject: out, options: [])
FileHandle.standardOutput.write(data)
FileHandle.standardOutput.write("\n".data(using: .utf8)!)
