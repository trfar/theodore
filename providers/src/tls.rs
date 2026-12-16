//! Certificate checks on the platforms where reqwest's platform verifier is
//! webpki over the system store (Linux and the BSDs). webpki takes a store
//! certificate only as an issuer, so a self-signed server certificate with the
//! CA flag set fails with `CaUsedAsEndEntity`, even when the user put that
//! exact certificate in the store or in `SSL_CERT_FILE`. OpenSSL, and so curl,
//! accepts a trusted self-signed certificate as the server certificate, CA
//! flag or not. The macOS and Windows verifiers do too, so this verifier wraps
//! the platform one and does the same.

use std::sync::{Arc, LazyLock};

use rustls::client::danger::{HandshakeSignatureValid, ServerCertVerified, ServerCertVerifier};
use rustls::client::verify_server_name;
use rustls::crypto::{CryptoProvider, aws_lc_rs};
use rustls::pki_types::{CertificateDer, ServerName, UnixTime};
use rustls::server::ParsedCertificate;
use rustls::{
    CertificateError, ClientConfig, DigitallySignedStruct, Error as TlsError, OtherError,
    SignatureScheme,
};
use rustls_platform_verifier::Verifier as PlatformVerifier;
use sha2::{Digest, Sha256};
use tracing::debug;
use webpki::Error as WebpkiError;

/// What reqwest offers for an HTTP/1-only client.
const HTTP1_ALPN: &[u8] = b"http/1.1";

/// Built once: reqwest would otherwise read and parse the whole store again
/// for every client.
static STORE_CONFIG: LazyLock<Option<ClientConfig>> = LazyLock::new(|| {
    build_store_config()
        .inspect_err(|error| debug!(%error, "system trust store unusable, reqwest reports why"))
        .ok()
});

type CertDigest = [u8; 32];

/// webpki checks the dates before the CA flag, so a certificate that fails on
/// the flag is in date. The name is checked here, because webpki checks it
/// only after the chain.
#[derive(Debug)]
struct StoreVerifier {
    platform: PlatformVerifier,
    store_certs: Vec<CertDigest>,
}

impl StoreVerifier {
    fn accept_store_cert(
        &self,
        end_entity: &CertificateDer<'_>,
        server_name: &ServerName<'_>,
    ) -> Result<ServerCertVerified, TlsError> {
        verify_server_name(&ParsedCertificate::try_from(end_entity)?, server_name)?;
        debug!(server = %server_name.to_str(), "accepted a self-signed CA certificate from the system store");
        Ok(ServerCertVerified::assertion())
    }
}

impl ServerCertVerifier for StoreVerifier {
    fn verify_server_cert(
        &self,
        end_entity: &CertificateDer<'_>,
        intermediates: &[CertificateDer<'_>],
        server_name: &ServerName<'_>,
        ocsp_response: &[u8],
        now: UnixTime,
    ) -> Result<ServerCertVerified, TlsError> {
        self.platform
            .verify_server_cert(end_entity, intermediates, server_name, ocsp_response, now)
            .or_else(|error| {
                if is_ca_used_as_end_entity(&error)
                    && self.store_certs.contains(&digest(end_entity))
                {
                    self.accept_store_cert(end_entity, server_name)
                } else {
                    Err(error)
                }
            })
    }

    fn verify_tls12_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, TlsError> {
        self.platform.verify_tls12_signature(message, cert, dss)
    }

    fn verify_tls13_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, TlsError> {
        self.platform.verify_tls13_signature(message, cert, dss)
    }

    fn supported_verify_schemes(&self) -> Vec<SignatureScheme> {
        self.platform.supported_verify_schemes()
    }
}

fn is_ca_used_as_end_entity(error: &TlsError) -> bool {
    matches!(
        error,
        TlsError::InvalidCertificate(CertificateError::Other(OtherError(inner)))
            if matches!(inner.downcast_ref::<WebpkiError>(), Some(WebpkiError::CaUsedAsEndEntity))
    )
}

fn digest(cert: &CertificateDer<'_>) -> CertDigest {
    Sha256::digest(cert).into()
}

/// `None` when the platform verifier cannot load the store, so reqwest builds
/// its own and fails with the same reason.
pub(crate) fn store_config() -> Option<ClientConfig> {
    STORE_CONFIG.clone()
}

/// The TLS setup reqwest builds for an HTTP/1-only client: its crypto
/// provider, TLS 1.2 and 1.3, and the platform verifier, which reads the
/// store the same way, `SSL_CERT_FILE` and `SSL_CERT_DIR` included.
fn build_store_config() -> Result<ClientConfig, TlsError> {
    let provider = CryptoProvider::get_default()
        .cloned()
        .unwrap_or_else(|| Arc::new(aws_lc_rs::default_provider()));
    let platform = PlatformVerifier::new(Arc::clone(&provider))?;
    let verifier = StoreVerifier {
        platform,
        store_certs: rustls_native_certs::load_native_certs()
            .certs
            .iter()
            .map(digest)
            .collect(),
    };
    let mut config = ClientConfig::builder_with_provider(provider)
        .with_safe_default_protocol_versions()?
        .dangerous()
        .with_custom_certificate_verifier(Arc::new(verifier))
        .with_no_client_auth();
    config.alpn_protocols = vec![HTTP1_ALPN.to_vec()];
    Ok(config)
}
