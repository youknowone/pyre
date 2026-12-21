fn new_backend() -> Box<dyn majit_backend::Backend> {
    let backend = majit_backend_cranelift::CraneliftBackend::new();
    backend.attach_default_test_descrs();
    Box::new(backend)
}

#[path = "../../majit-backend/tests/support/eager.rs"]
mod conformance;
