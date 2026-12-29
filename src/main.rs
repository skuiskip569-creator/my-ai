use std::collections::{HashMap, HashSet};
use std::io::{BufRead, BufReader, Write};
use std::net::{TcpListener, TcpStream};
use std::thread;
use std::time::Duration;

// Training examples: (topic, sentence). Add your own to teach it more.
const EXAMPLES: &[(&str, &str)] = &[
    ("greeting", "hi"), ("greeting", "hello"), ("greeting", "hey there"), ("greeting", "good morning"),
    ("name", "what is your name"), ("name", "who are you"),
    ("rust", "what is rust"), ("rust", "tell me about rust programming"),
    ("github", "what is github"), ("github", "how do i use git hub"),
    ("bye", "bye"), ("bye", "goodbye"), ("bye", "see you later"),
];

fn reply(topic: &str) -> &'static str {
    match topic {
        "greeting" => "Hello! How can I help you?",
        "name" => "I am a small AI written in Rust.",
        "rust" => "Rust is a fast and memory-safe programming language.",
        "github" => "GitHub is a website for storing and sharing Git projects.",
        "bye" => "Goodbye!",
        _ => "I don't know that yet.",
    }
}

fn words(text: &str) -> Vec<String> {
    text.to_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .map(String::from)
        .collect()
}

// A Naive Bayes classifier: it counts which words appear under each topic.
struct Model {
    counts: HashMap<&'static str, HashMap<String, f64>>,
    examples: HashMap<&'static str, f64>,
    vocab: HashSet<String>,
}

impl Model {
    fn train() -> Self {
        let mut m = Model { counts: HashMap::new(), examples: HashMap::new(), vocab: HashSet::new() };
        for &(topic, sentence) in EXAMPLES {
            *m.examples.entry(topic).or_insert(0.0) += 1.0;
            for w in words(sentence) {
                *m.counts.entry(topic).or_default().entry(w.clone()).or_insert(0.0) += 1.0;
                m.vocab.insert(w);
            }
        }
        m
    }

    fn predict(&self, text: &str) -> &'static str {
        let known: Vec<String> = words(text).into_iter().filter(|w| self.vocab.contains(w)).collect();
        if known.is_empty() {
            return "unknown";
        }
        let score = |topic: &str| {
            let counts = &self.counts[topic];
            let total: f64 = counts.values().sum();
            let mut s = (self.examples[topic] / EXAMPLES.len() as f64).ln();
            for w in &known {
                let c = counts.get(w).copied().unwrap_or(0.0);
                s += ((c + 1.0) / (total + self.vocab.len() as f64)).ln();
            }
            s
        };
        self.examples.keys().copied()
            .max_by(|a, b| score(a).total_cmp(&score(b)))
            .unwrap_or("unknown")
    }
}

impl Model {
    // Describes the steps the model takes, so the page can show them.
    fn think(&self, text: &str) -> String {
        let all = words(text);
        let (known, new): (Vec<String>, Vec<String>) =
            all.into_iter().partition(|w| self.vocab.contains(w));
        format!(
            "Words I know: {}. Words I don't know: {}. Chosen topic: {}.",
            list(&known),
            list(&new),
            self.predict(text)
        )
    }
}

fn list(words: &[String]) -> String {
    if words.is_empty() { "none".to_string() } else { words.join(", ") }
}

// Works out simple sums such as "2+2" or "two plus two".
fn calculate(text: &str) -> Option<String> {
    let mut t = text.to_lowercase();
    for (word, sign) in [("multiplied by", "*"), ("divided by", "/"), ("plus", "+"), ("minus", "-"), ("times", "*"), ("what is", "")] {
        t = t.replace(word, sign);
    }
    for (n, word) in ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"].iter().enumerate() {
        t = t.replace(word, &n.to_string());
    }
    let mut t: String = t.chars().filter(|c| !c.is_whitespace()).collect();
    t = t.trim_end_matches(['?', '=', '.']).to_string();

    // Split into numbers and signs, doing * and / as we go.
    let mut terms: Vec<f64> = Vec::new();
    let mut sign = '+';
    let mut number = String::new();
    let mut signs = 0;
    for c in t.chars().chain(['#']) {
        if c.is_ascii_digit() || c == '.' {
            number.push(c);
            continue;
        }
        if !"+-*/%#".contains(c) {
            return None;
        }
        let n: f64 = number.parse().ok()?;
        number.clear();
        match sign {
            '*' => *terms.last_mut()? *= n,
            '/' => *terms.last_mut()? /= n,
            '%' => *terms.last_mut()? %= n,
            '-' => terms.push(-n),
            _ => terms.push(n),
        }
        if c != '#' {
            signs += 1;
            sign = c;
        }
    }
    let result: f64 = terms.iter().sum();
    if signs == 0 {
        None
    } else if result.is_finite() {
        Some(((result * 1e10).round() / 1e10).to_string())
    } else {
        Some("You cannot divide by zero.".to_string())
    }
}

// The web page shown in the browser.
const PAGE: &str = r#"<!doctype html>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>My AI</title>
<body style="font-family:sans-serif;max-width:600px;margin:auto;padding:16px">
<h1>My AI</h1>
<div id="chat"></div>
<form id="form"><input id="box" autocomplete="off" placeholder="Type here"> <button>Send</button></form>
<script>
function add(text) {
  const p = document.createElement('p');
  p.textContent = text;
  chat.appendChild(p);
}
form.onsubmit = async (e) => {
  e.preventDefault();
  const text = box.value.trim();
  if (!text) return;
  box.value = '';
  add('You: ' + text);
  const q = encodeURIComponent(text);
  try {
    const r = await fetch('/ask?q=' + q);
    const [thinking, answer] = (await r.text()).split('\n');
    const d = document.createElement('details');
    const t = document.createElement('summary');
    t.textContent = 'Thinking';
    d.append(t, thinking);
    chat.appendChild(d);
    add('AI: ' + answer);
  } catch {
    add('The server is not running.');
  }
};
</script>"#;

// Turns codes such as %2B back into characters such as +.
fn decode(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while i < b.len() {
        let hex = s.get(i + 1..i + 3).and_then(|h| u8::from_str_radix(h, 16).ok());
        match (b[i], hex) {
            (b'%', Some(v)) => {
                out.push(v);
                i += 3;
            }
            (c, _) => {
                out.push(c);
                i += 1;
            }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn handle(mut stream: TcpStream) -> std::io::Result<()> {
    stream.set_read_timeout(Some(Duration::from_secs(5)))?;
    let mut reader = BufReader::new(stream.try_clone()?);
    let mut first = String::new();
    reader.read_line(&mut first)?;
    // Read the rest of the request headers.
    let mut line = String::new();
    while reader.read_line(&mut line)? > 2 {
        line.clear();
    }

    let path = first.split_whitespace().nth(1).unwrap_or("/");
    let (kind, body) = match path.strip_prefix("/ask?q=") {
        Some(q) => {
            let text = decode(q);
            let body = match calculate(&text) {
                Some(result) => format!("This is math, so I calculated it myself.\n{result}"),
                None => {
                    let model = Model::train();
                    format!("{}\n{}", model.think(&text), reply(model.predict(&text)))
                }
            };
            ("text/plain", body)
        }
        None => ("text/html", PAGE.to_string()),
    };
    write!(
        stream,
        "HTTP/1.1 200 OK\r\nContent-Type: {kind}; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )
}

fn main() -> std::io::Result<()> {
    let listener = TcpListener::bind("127.0.0.1:8080")?;
    println!("Open http://127.0.0.1:8080 in your browser (Ctrl+C to stop)");
    for stream in listener.incoming() {
        let stream = stream?;
        thread::spawn(move || {
            if let Err(e) = handle(stream) {
                eprintln!("Request failed: {e}");
            }
        });
    }
    Ok(())
}
