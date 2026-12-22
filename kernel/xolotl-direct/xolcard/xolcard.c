// xolcard.c - Xolotl card to card (22 Dec 2026).  GPL, NO nvidia symbols (as xolp2p.c).
// A VRAM window of one card, pinned to its BAR1 by p2pgate HOLD, gets ordinary ZONE_DEVICE pages (MEMORY_DEVICE_GENERIC)
// and a mapping in window order.  Another card then registers that mapping with the stock cudaHostRegister, and its copy
// engines and kernels reach the window over PCIe without a stop in RAM.  The NVIDIA driver and libcuda stay as they are.
//
// Rules:
//  - ONE DIRECTION OF REQUESTS: only the second card may read or write the window.  Two cards reading each other's BAR1
//    at once can deadlock PCIe (why NVIDIA's driver refuses BAR addresses in cudaHostRegister's IO-memory mode).
//  - A window lives until its last pin is gone: a closed fd whose pages are still pinned is parked and looked at again
//    every second.  It keeps p2pgate's file open too, so BAR1 cannot be given to something else under a running card.
//  - Nothing outlives the window: memunmap_pages at the end, no state until reboot, rmmod works when nothing is mapped.
#include <linux/module.h>
#include <linux/miscdevice.h>
#include <linux/fs.h>
#include <linux/file.h>
#include <linux/mm.h>
#include <linux/slab.h>
#include <linux/uaccess.h>
#include <linux/pci.h>
#include <linux/memremap.h>
#include <linux/mutex.h>
#include <linux/workqueue.h>

struct xolcard_map { __u64 bus, len; __s32 gate_fd; __s32 status; __u64 bar_start, bar_len; };
#define XOLCARD_MAP _IOWR('x', 3, struct xolcard_map)

#define XC_MAGIC 0x584f4c43u              /* "XOLC" */
#define XC_STEP  (2ull << 20)             /* memremap_pages works in 2 MiB subsections */
#define XC_MAX   (1ull << 30)

struct xc_win {
    u32 magic;
    bool mapped;
    u64 bus, len;
    struct dev_pagemap pgmap;
    struct pci_dev *gpu;
    struct file *gate;                    /* p2pgate's file: its HOLD ends when this reference goes */
    struct list_head parked;
};

static DEFINE_MUTEX(xc_lock);
static LIST_HEAD(xc_parked);
static void xc_look_again(struct work_struct *w);
static DECLARE_DELAYED_WORK(xc_work, xc_look_again);

static struct pci_dev *find_gpu(u64 bus, u64 len)
{
    struct pci_dev *d = NULL;
    while ((d = pci_get_device(PCI_VENDOR_ID_NVIDIA, PCI_ANY_ID, d)))
        if ((d->class >> 16) == PCI_BASE_CLASS_DISPLAY && bus >= pci_resource_start(d, 1) &&
            bus + len <= pci_resource_start(d, 1) + pci_resource_len(d, 1))
            return d;                     /* reference held */
    return NULL;
}

/* generic device pages rest at a count of 1; anything above is a mapping or a pin */
static bool xc_idle(const struct xc_win *w)
{
    u64 off;
    for (off = 0; off < w->len; off += PAGE_SIZE)
        if (page_ref_count(pfn_to_page(PHYS_PFN(w->bus + off))) != 1) return false;
    return true;
}

static void xc_destroy(struct xc_win *w)
{
    memunmap_pages(&w->pgmap);
    pr_info("xolcard: window 0x%llx +0x%llx gone\n", w->bus, w->len);
    fput(w->gate);                        /* only now may BAR1 be reused */
    pci_dev_put(w->gpu);
    w->magic = 0;
    kfree(w);
}

static void xc_look_again(struct work_struct *work)
{
    struct xc_win *w, *n;
    bool left;
    mutex_lock(&xc_lock);
    list_for_each_entry_safe(w, n, &xc_parked, parked)
        if (xc_idle(w)) { list_del(&w->parked); xc_destroy(w); module_put(THIS_MODULE); }
    left = !list_empty(&xc_parked);
    mutex_unlock(&xc_lock);
    if (left) schedule_delayed_work(&xc_work, HZ);
}

static bool is_gate(struct file *f)
{
    return S_ISCHR(file_inode(f)->i_mode) && imajor(file_inode(f)) == MISC_MAJOR &&
           !strcmp(f->f_path.dentry->d_name.name, "p2pgate");
}

static long xc_map(struct file *f, unsigned long arg)
{
    struct xolcard_map r;
    struct xc_win *w;
    void *va;
    u64 a;
    long rc = 0;
    if (copy_from_user(&r, (void __user *) arg, sizeof(r))) return -EFAULT;
    if (!r.len || r.len > XC_MAX || (r.bus | r.len) & (XC_STEP - 1)) return -EINVAL;
    w = kzalloc(sizeof(*w), GFP_KERNEL);
    if (!w) return -ENOMEM;
    mutex_lock(&xc_lock);
    if (f->private_data) { rc = -EBUSY; goto fail; }
    w->gate = fget(r.gate_fd);
    if (!w->gate || !is_gate(w->gate)) { rc = -EBADF; goto fail; }
    w->gpu = find_gpu(r.bus, r.len);
    if (!w->gpu) { rc = -ENODEV; goto fail; }
    r.bar_start = pci_resource_start(w->gpu, 1); r.bar_len = pci_resource_len(w->gpu, 1);
    for (a = r.bus; a < r.bus + r.len; a += XC_STEP) {   /* xolp2p's blocks stay registered: the caller tries another window */
        struct dev_pagemap *pm = get_dev_pagemap(PHYS_PFN(a));
        if (pm) { put_dev_pagemap(pm); rc = -EEXIST; goto fail; }
    }
    w->bus = r.bus; w->len = r.len;
    w->pgmap.type = MEMORY_DEVICE_GENERIC;
    w->pgmap.nr_range = 1;
    w->pgmap.range.start = r.bus; w->pgmap.range.end = r.bus + r.len - 1;
    va = memremap_pages(&w->pgmap, dev_to_node(&w->gpu->dev));
    if (IS_ERR(va)) { rc = PTR_ERR(va); goto fail; }
    w->magic = XC_MAGIC;
    f->private_data = w;
    pr_info("xolcard: %s window 0x%llx +0x%llx ready\n", pci_name(w->gpu), w->bus, w->len);
    mutex_unlock(&xc_lock);
    r.status = 0;
    return copy_to_user((void __user *) arg, &r, sizeof(r)) ? -EFAULT : 0;   /* the fd owns the window either way */
fail:
    mutex_unlock(&xc_lock);
    if (w->gpu) pci_dev_put(w->gpu);
    if (w->gate) fput(w->gate);
    kfree(w);
    return rc;
}

static int xc_mmap(struct file *f, struct vm_area_struct *vma)
{
    struct xc_win *w = f->private_data;
    unsigned long off;
    int rc = 0;
    if (!w || w->magic != XC_MAGIC) return -ENXIO;
    if (!(vma->vm_flags & VM_MAYSHARE) || vma->vm_pgoff || vma->vm_end - vma->vm_start != w->len) return -EINVAL;
    mutex_lock(&xc_lock);
    if (w->mapped) { mutex_unlock(&xc_lock); return -EBUSY; }
    vma->vm_page_prot = pgprot_noncached(vma->vm_page_prot);
    vm_flags_set(vma, VM_DONTCOPY | VM_DONTEXPAND | VM_DONTDUMP);
    for (off = 0; off < w->len && !rc; off += PAGE_SIZE)
        rc = vm_insert_page(vma, vma->vm_start + off, pfn_to_page(PHYS_PFN(w->bus + off)));
    w->mapped = !rc;                      /* on failure the torn-down vma gives its page references back */
    mutex_unlock(&xc_lock);
    return rc;
}

static long xc_ioctl(struct file *f, unsigned int cmd, unsigned long arg) { return cmd == XOLCARD_MAP ? xc_map(f, arg) : -ENOTTY; }

/* misc_open() leaves the miscdevice in private_data: this driver keeps its window there, so it starts NULL */
static int xc_open(struct inode *ino, struct file *f) { f->private_data = NULL; return 0; }

static int xc_release(struct inode *ino, struct file *f)
{
    struct xc_win *w = f->private_data;
    f->private_data = NULL;
    if (!w) return 0;
    if (w->magic != XC_MAGIC) { WARN_ONCE(1, "xolcard: not a window\n"); return 0; }
    mutex_lock(&xc_lock);
    if (xc_idle(w)) {
        xc_destroy(w);
    } else {
        pr_info("xolcard: window 0x%llx still pinned, parked\n", w->bus);
        __module_get(THIS_MODULE);
        list_add(&w->parked, &xc_parked);
        schedule_delayed_work(&xc_work, HZ);
    }
    mutex_unlock(&xc_lock);
    return 0;
}

static const struct file_operations fops = { .owner = THIS_MODULE, .open = xc_open, .unlocked_ioctl = xc_ioctl, .mmap = xc_mmap, .release = xc_release };
static struct miscdevice dev = { .minor = MISC_DYNAMIC_MINOR, .name = "xolcard", .fops = &fops, .mode = 0600 };
static int __init xc_init(void) { return misc_register(&dev); }
static void __exit xc_exit(void) { misc_deregister(&dev); cancel_delayed_work_sync(&xc_work); }
module_init(xc_init);
module_exit(xc_exit);
MODULE_LICENSE("GPL");
MODULE_DESCRIPTION("Xolotl card to card: a held VRAM window as device pages another card can register");
