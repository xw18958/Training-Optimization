/* The server's older driver rejects LLMQ's optional PCIe counter fields with INVALID_ARGUMENT. */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <nvml.h>
#include <pthread.h>

/* These field IDs were added after the NVML headers shipped with driver 550. */
#ifndef NVML_FI_DEV_PCIE_COUNT_TX_BYTES
#define NVML_FI_DEV_PCIE_COUNT_TX_BYTES 197
#define NVML_FI_DEV_PCIE_COUNT_RX_BYTES 198
#endif

typedef nvmlReturn_t (*get_fields_fn)(nvmlDevice_t, int, nvmlFieldValue_t *);

static pthread_once_t resolve_once = PTHREAD_ONCE_INIT;
static get_fields_fn get_fields;

static void resolve_get_fields(void) {
    void *library = dlopen("libnvidia-ml.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (library != NULL) {
        get_fields = (get_fields_fn)dlsym(library, "nvmlDeviceGetFieldValues");
    }
}

nvmlReturn_t nvmlDeviceGetFieldValues(nvmlDevice_t device, int count, nvmlFieldValue_t *fields) {
    pthread_once(&resolve_once, resolve_get_fields);
    if (get_fields == NULL) {
        return NVML_ERROR_FUNCTION_NOT_FOUND;
    }

    nvmlReturn_t status = get_fields(device, count, fields);
    if (status == NVML_SUCCESS) {
        for (int i = 0; i < count; ++i) {
            unsigned int field = fields[i].fieldId;
            if ((field == NVML_FI_DEV_PCIE_COUNT_RX_BYTES || field == NVML_FI_DEV_PCIE_COUNT_TX_BYTES)
                && fields[i].nvmlReturn == NVML_ERROR_INVALID_ARGUMENT) {
                fields[i].nvmlReturn = NVML_ERROR_NOT_SUPPORTED;
            }
        }
    }
    return status;
}
