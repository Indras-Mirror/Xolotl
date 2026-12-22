# xolcard: gives a held VRAM window ordinary device pages, so a second card can register it with cudaHostRegister (GPL, no NVIDIA symbols).
obj-m := xolcard.o
KDIR ?= /lib/modules/$(shell uname -r)/build
all:
	$(MAKE) -C $(KDIR) M=$(CURDIR) modules
clean:
	$(MAKE) -C $(KDIR) M=$(CURDIR) clean
