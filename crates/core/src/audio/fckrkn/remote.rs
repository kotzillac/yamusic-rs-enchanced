use reqwest::{blocking::Client, redirect::Policy, StatusCode, Url};
use std::io::Read;
use std::sync::OnceLock;
use std::time::Duration;

use super::MAX_BYTES;

const REQUEST_TIMEOUT: Duration = Duration::from_secs(2);

pub(super) fn fetch(base: &str, id: &str) -> Option<Vec<u8>> {
    static CLIENT: OnceLock<Option<Client>> = OnceLock::new();
    let url = container_url(base, id)?;
    let client = CLIENT
        .get_or_init(|| client_builder().https_only(true).build().ok())
        .as_ref()?;
    fetch_url(client, url, REQUEST_TIMEOUT)
}

fn client_builder() -> reqwest::blocking::ClientBuilder {
    Client::builder()
        .connect_timeout(Duration::from_secs(1))
        .redirect(Policy::none())
        .no_proxy()
        .gzip(false)
}

fn container_url(base: &str, id: &str) -> Option<Url> {
    if id.is_empty() || !id.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let mut url = Url::parse(base).ok()?;
    if url.scheme() != "https"
        || !url.has_host()
        || !url.username().is_empty()
        || url.password().is_some()
        || url.query().is_some()
        || url.fragment().is_some()
    {
        return None;
    }
    url.path_segments_mut()
        .ok()?
        .pop_if_empty()
        .push(&format!("{id}.fckrkn"));
    Some(url)
}

fn fetch_url(client: &Client, url: Url, timeout: Duration) -> Option<Vec<u8>> {
    // RequestBuilder's timeout covers receiving the response body as well as the headers.
    let response = client.get(url).timeout(timeout).send().ok()?;
    if response.status() != StatusCode::OK
        || response
            .content_length()
            .is_some_and(|len| len > MAX_BYTES as u64)
    {
        return None;
    }
    let mut bytes = Vec::new();
    response
        .take(MAX_BYTES as u64 + 1)
        .read_to_end(&mut bytes)
        .ok()?;
    (bytes.len() <= MAX_BYTES).then_some(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{BufRead, BufReader, Write};
    use std::net::{TcpListener, TcpStream};
    use std::thread;

    #[test]
    fn url_requires_https_and_a_plain_base_directory() {
        for base in [
            "http://host/path",
            "file:///path",
            "https://user@host/path",
            "https://:password@host/path",
            "https://host/path?",
            "https://host/path#",
        ] {
            assert!(container_url(base, "123").is_none(), "{base}");
        }
        for id in ["", "12/34", "../12", "123:456", "%31"] {
            assert!(container_url("https://host/base", id).is_none(), "{id}");
        }
        for base in ["https://host/base%20dir", "https://host/base%20dir/"] {
            assert_eq!(
                container_url(base, "123").unwrap().as_str(),
                "https://host/base%20dir/123.fckrkn"
            );
        }
        assert_eq!(
            container_url("https://host", "123").unwrap().as_str(),
            "https://host/123.fckrkn"
        );
    }

    fn loopback(
        serve: impl FnOnce(TcpStream) + Send + 'static,
        timeout: Duration,
    ) -> Option<Vec<u8>> {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = Url::parse(&format!(
            "http://{}/123.fckrkn",
            listener.local_addr().unwrap()
        ))
        .unwrap();
        let server = thread::spawn(move || {
            let (stream, _) = listener.accept().unwrap();
            let mut reader = BufReader::new(stream);
            loop {
                let mut line = String::new();
                if reader.read_line(&mut line).unwrap() == 0 || line == "\r\n" {
                    break;
                }
            }
            serve(reader.into_inner());
        });
        // The production client additionally enforces HTTPS before opening a connection.
        let received = fetch_url(&client_builder().build().unwrap(), url, timeout);
        server.join().unwrap();
        received
    }

    #[test]
    fn accepts_only_complete_successful_responses() {
        for (response, expected) in [
            (
                "200 OK\r\nContent-Length: 6\r\n\r\nFCKRKN",
                Some(b"FCKRKN".to_vec()),
            ),
            ("200 OK\r\nContent-Length: 8\r\n\r\nFCKRKN", None),
            ("404 Not Found\r\nContent-Length: 0\r\n\r\n", None),
            (
                "302 Found\r\nLocation: /other\r\nContent-Length: 0\r\n\r\n",
                None,
            ),
        ] {
            assert_eq!(
                loopback(
                    move |mut stream| {
                        write!(stream, "HTTP/1.1 {response}").unwrap();
                    },
                    REQUEST_TIMEOUT
                ),
                expected
            );
        }
    }

    #[test]
    fn limits_response_size_even_without_content_length() {
        for header in [
            format!("Content-Length: {}\r\n", MAX_BYTES + 1),
            String::new(),
        ] {
            assert!(loopback(
                move |mut stream| {
                    write!(
                        stream,
                        "HTTP/1.1 200 OK\r\n{header}Connection: close\r\n\r\n"
                    )
                    .unwrap();
                    if header.is_empty() {
                        let _ = stream.write_all(&vec![0; MAX_BYTES + 1]);
                    }
                },
                REQUEST_TIMEOUT
            )
            .is_none());
        }
    }

    #[test]
    fn request_timeout_includes_the_response_body() {
        assert!(loopback(
            |mut stream| {
                stream
                    .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 6\r\n\r\nF")
                    .unwrap();
                for byte in b"CKRKN" {
                    thread::sleep(Duration::from_millis(100));
                    if stream.write_all(&[*byte]).is_err() {
                        break;
                    }
                }
            },
            Duration::from_millis(350)
        )
        .is_none());
    }
}
